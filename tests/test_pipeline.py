import dataclasses
import json

import numpy as np
import pytest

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
    assert any("says 'cold'" in d for d in pipeline.clip_warnings(man, idle)[1])        # the file name counts for a part too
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



def test_what_a_guided_clip_takes_from_its_guide_is_said_and_does_not_count_as_tracked(tmp_path):
    man = car(tmp_path, [("revs", "exhaust", "rev")])
    man.clips[0].anchors, man.clips[0].guide = [(1.0, 2000.0)], True
    tr = tracked(man, "revs", flat(2000, 5))
    tr.filled = np.arange(len(tr.rpm)) >= 50                       # all but the first half second is the curve itself
    assert tr.followed.sum() == 50
    w, doubts = pipeline.clip_warnings(man, tr)
    assert any("90 % of what is tracked is the curve through the anchors itself" in d for d in doubts)
    assert any("tracked in under 20 %" in x for x in w)
    tr.filled[:] = False
    w, doubts = pipeline.clip_warnings(man, tr)
    assert len(doubts) == 1 and "curve through the anchors itself" not in doubts[0] and not any("under 20 %" in x for x in w)


def test_the_cache_of_a_part_whose_trim_was_edited_is_removed(tmp_path):
    import soundfile as sf

    from carsynth.testing import synth_engine as se

    (tmp_path / "raw").mkdir()
    sf.write(tmp_path / "raw" / "video.wav", se.render_steady("i4", 850.0, 0.1, "exhaust", dur=8.0).audio.astype(np.float32), se.SR)
    clips = ("  - {file: raw/video.wav, position: exhaust, kind: idle, trim: [0.5, 3.5]}\n"
             "  - {file: raw/video.wav, position: exhaust, kind: idle, trim: [4.0, 7.5]}")
    (tmp_path / "car.yaml").write_text(CAR.format(clips=clips, rest=""))
    pipeline.analyse(manifest.load(tmp_path))
    assert sorted(f.name.split(".")[0] for f in (tmp_path / "work").glob("*.npz")) == ["video_0p5_3p5s", "video_4_7p5s"]
    (tmp_path / "car.yaml").write_text(CAR.format(clips=clips.replace("[0.5, 3.5]", "[1.0, 3.5]"), rest=""))
    pipeline.analyse(manifest.load(tmp_path))
    assert sorted(f.name.split(".")[0] for f in (tmp_path / "work").glob("*.npz")) == ["video_1_3p5s", "video_4_7p5s"]


def recorded(man, i, y, rpm):
    """Clip i of the car as a tracker would hand it over, with a constant true RPM."""
    n = int(len(y) / pipeline.SR / HOP)
    return pipeline.Tracked(man.clips[i], y, np.arange(n) * HOP, np.full(n, float(rpm)), np.ones(n), {})


def two_setups(tmp_path, setups=("", ""), rpms=(3000.0, 3000.0)):
    """The same engine recorded twice at a steady RPM, the second time duller, boomier and 10 dB quieter."""
    from carsynth import position
    from carsynth.testing import synth_engine as se

    eq = np.array([60.0, 250.0, 1000.0, 8000.0]), np.array([-4.0, -10.0, -12.0, -18.0])
    man = car(tmp_path, [("a", "exhaust", "hold"), ("b", "exhaust", "hold")])
    for c, setup in zip(man.clips, setups):
        c.setup = setup
    y = [se.render_steady("i4", r, 0.5, "exhaust", dur=4.0).audio.astype(float) for r in rpms]
    return man, [recorded(man, 0, y[0], rpms[0]), recorded(man, 1, position.apply_curve(y[1], pipeline.SR, *eq), rpms[1])]


def tone_gap(tracked):
    from carsynth import position

    fc, a = position.band_spectrum_db(tracked[0].y, pipeline.SR)
    _, b = position.band_spectrum_db(tracked[1].y, pipeline.SR)
    return float(np.abs(a - b)[(fc > 60) & (fc < 8000)].mean())


def test_recordings_that_cover_the_same_rpm_are_brought_to_one_tone_and_level(tmp_path):
    man, clips = two_setups(tmp_path)
    before = [t.y.copy() for t in clips]
    out, notes = pipeline.match_recordings(man, "exhaust", clips)
    assert tone_gap(clips) > 8.0 and tone_gap(out) < 1.0 and notes == []
    assert all(np.array_equal(t.y, y) for t, y in zip(clips, before)) and [len(t.y) for t in out] == [len(y) for y in before]


def test_recordings_no_rpm_links_are_left_alone_and_said_so(tmp_path):
    man, clips = two_setups(tmp_path, rpms=(2000.0, 5000.0))
    out, notes = pipeline.match_recordings(man, "exhaust", clips)
    assert all(a.y is b.y for a, b in zip(out, clips)) and len(notes) == 1 and "changed nothing" in notes[0]


def test_a_setup_name_joins_files_and_splits_the_parts_of_one(tmp_path):
    man, clips = two_setups(tmp_path, setups=("phone", "phone"))
    out, notes = pipeline.match_recordings(man, "exhaust", clips)
    assert all(a.y is b.y for a, b in zip(out, clips)) and notes == []                  # recorded alike: nothing to match
    for c in man.clips:
        c.file = "raw/a.mp3"
    man.clips[1].setup = "after the cut"
    man.clips[0].setup = ""
    assert tone_gap(pipeline.match_recordings(man, "exhaust", clips)[0]) < 1.0


def test_idles_of_different_recordings_are_levelled_with_the_ladder_and_a_lone_idle_keeps_its_level(tmp_path):
    man = car(tmp_path, [("idle", "exhaust", "idle")])
    tone = np.sin(2 * np.pi * 100 * np.arange(pipeline.SR) / pipeline.SR)

    def levels(idles):
        ladder = [pipeline.Loop("exhaust", "any", r, tone * 10 ** (db / 20), 8, 1.0, 0.0, [], files=f) for r, db, f in idles]
        ladder += [pipeline.Loop("exhaust", "on", r, tone * 10 ** (-20 / 20), 8, 1.0, 0.0, [], files=("revs",)) for r in (1500.0, 2000.0, 3000.0, 4000.0, 5000.0)]
        pipeline.apply_levels(man, ladder)
        db = [10 * np.log10(np.mean(lp.audio ** 2)) for lp in ladder]
        return [round(float(x - db[-1]), 1) for x in db[:len(idles)]], [lp.natural_db for lp in ladder]

    lone, natural = levels([(850.0, -34.0, ("a",))])
    assert abs(lone[0] + 14.0) < 1.0 and np.allclose(natural, [-14.0] + [0.0] * 5)
    same, _ = levels([(700.0, -20.0, ("a",)), (980.0, -30.0, ("a",))])
    assert same[1] - same[0] == -10.0                                                    # one recording: a real difference
    other, _ = levels([(700.0, -20.0, ("a",)), (980.0, -30.0, ("b",))])
    assert abs(other[1] - other[0]) < 3.0
    man.output.loads = ("off", "on")                                                     # no off loops were built
    other, _ = levels([(700.0, -20.0, ("a",)), (980.0, -30.0, ("b",))])
    assert abs(other[1] - other[0]) < 3.0


def test_an_idle_is_not_matched_to_a_pull_through_idle_rpm(tmp_path):
    from carsynth.testing import synth_engine as se

    man = car(tmp_path, [("idle", "exhaust", "idle"), ("sweep", "exhaust", "sweep")])       # one microphone, two files
    clips = []
    for i, kind in enumerate(("idle", "sweep")):
        r = se.render_case("i4", kind, "exhaust", seed=3)
        rpm = r.rpm[::pipeline.SR // 100].astype(float).copy()
        rpm[r.state[::pipeline.SR // 100] != 2] = np.nan
        clips.append(pipeline.Tracked(man.clips[i], r.audio.astype(float), np.arange(len(rpm)) * HOP, rpm, np.where(np.isfinite(rpm), 1.0, 0.0), {}))
    out, _ = pipeline.match_recordings(man, "exhaust", clips)
    change = [10 * np.log10(np.mean(o.y ** 2) / np.mean(c.y ** 2)) for o, c in zip(out, clips)]
    assert abs(change[0] - change[1]) < 4.0


def test_a_recording_without_treble_does_not_dull_the_others(tmp_path):
    from scipy import signal

    from carsynth import position

    man, clips = two_setups(tmp_path)
    clips[1].y = signal.sosfiltfilt(signal.butter(12, 5000, fs=pipeline.SR, output="sos"), clips[0].y)
    out, _ = pipeline.match_recordings(man, "exhaust", clips)
    fc, a = position.band_spectrum_db(clips[0].y, pipeline.SR)
    _, b = position.band_spectrum_db(out[0].y, pipeline.SR)
    assert np.abs((b - a)[(fc > 60) & (fc < 3000)]).max() < 0.5
    assert np.abs((b - a)[(fc > 60) & (fc < 16000)]).max() < 7.0          # bands the dull one does not hold are no reason to cut 12 dB


def test_same_named_files_in_different_folders_are_two_recordings(tmp_path):
    man, clips = two_setups(tmp_path)
    man.clips[0].file, man.clips[1].file = "raw/kerb/video.mp3", "raw/garage/video.mp3"
    assert tone_gap(pipeline.match_recordings(man, "exhaust", clips)[0]) < 1.0


def test_build_uses_the_matched_recordings_when_asked_and_lists_the_natural_level(tmp_path):
    import soundfile as sf

    from carsynth import position

    man, clips = two_setups(tmp_path)
    for t, name in zip(clips, "ab"):
        sf.write(tmp_path / "raw" / f"{name}.wav", 0.5 * t.y / np.abs(clips[0].y).max(), pipeline.SR, subtype="FLOAT")
    lines = "\n".join(f"  - {{file: raw/{n}.wav, position: exhaust, kind: hold, rpm_hint: {{min: 2600, max: 3400}}, use: {u}}}" for n, u in (("a", "true"), ("b", "USE")))

    def loop(use, match):
        rest = f"output: {{rpms: [3000], loads: [on], level: natural, match_recordings: {match}}}"
        (tmp_path / "car.yaml").write_text(CAR.format(clips=lines.replace("USE", use), rest=rest))
        res = pipeline.build(manifest.load(tmp_path), use_cache=False)
        fc, db = position.band_spectrum_db(res["loops"][0].audio, pipeline.SR)
        k = (fc > 60) & (fc < 8000)
        return db[k] - db[k].mean()

    first = loop("false", "false")
    moved = np.abs(loop("true", "true") - first).max()
    assert moved > 1.5                                                     # half way towards the duller recording
    assert json.loads((tmp_path / "out" / "loops.json").read_text())["loops"][0]["natural_db"] == 0.0


def test_where_a_start_sample_is_cut_does_not_depend_on_the_eq():
    from carsynth import oneshots, position
    from carsynth.testing import synth_engine as se

    r = se.render_case("i4", "cold_start", "exhaust", seed=1)
    rpm = r.rpm[::pipeline.SR // 100].astype(float).copy()
    rpm[r.state[::pipeline.SR // 100] != 2] = np.nan
    y, t = r.audio.astype(float), np.arange(len(rpm)) * HOP
    dull = position.apply_curve(y, pipeline.SR, np.array([50.0, 8000.0]), np.array([10.0, -20.0]))
    a, b = oneshots.extract_start(y, pipeline.SR, t, rpm), oneshots.extract_start(y, pipeline.SR, t, rpm, dull)
    assert (a["onset_s"], a["end_s"], len(a["audio"])) == (b["onset_s"], b["end_s"], len(b["audio"])) and not np.allclose(a["audio"], b["audio"])


def test_a_named_recording_keeps_its_tone_and_the_other_is_brought_to_it(tmp_path):
    from carsynth import position

    man, clips = two_setups(tmp_path)
    man.output.match_recordings = ("raw/a.mp3",)
    out, _ = pipeline.match_recordings(man, "exhaust", clips)
    fc, a = position.band_spectrum_db(clips[0].y, pipeline.SR)
    _, b = position.band_spectrum_db(out[0].y, pipeline.SR)
    assert np.abs(a - b)[(fc > 60) & (fc < 8000)].max() < 0.1 and tone_gap(out) < 0.6 * tone_gap(clips)


def test_a_coast_is_closed_throttle_material_only(tmp_path):
    man = car(tmp_path, [("coast", "exhaust", "coast"), ("hold", "exhaust", "hold")])
    coast, hold = tracked(man, "coast", flat(2000, 4)), tracked(man, "hold", flat(2000, 4))
    assert pipeline.load_mask(coast, "off").mean() > 0.95 and not pipeline.load_mask(coast, "on").any()
    assert pipeline.load_mask(hold, "on").mean() > 0.95 and not pipeline.load_mask(hold, "off").any()
    motion = pipeline._motion(coast)
    assert motion["off"].all() and not motion["steady"].any()


def test_a_coast_builds_the_off_throttle_loop(tmp_path):
    from carsynth.testing import synth_engine as se

    man = car(tmp_path, [("coast", "exhaust", "coast")], "output: {rpms: [2000]}")
    y = se.render_steady("i4", 2000.0, 0.05, "exhaust", dur=4.0).audio.astype(float)
    loops, _ = pipeline.build_position(man, "exhaust", [recorded(man, 0, y, 2000.0)], 850.0, [2000.0])
    off = [lp for lp in loops if lp.load == "off"]
    assert len(off) == 1 and (off[0].other_direction or 0.0) == 0.0


def layered(tmp_path, rpms=(3000.0,)):
    from carsynth.testing import synth_engine as se

    man = car(tmp_path, [("a", "exhaust", "hold"), ("b", "exhaust", "pull")], "output: {rpms: [3000], loads: [on]}")
    man.clips[1].layer, man.output.layers = "second", {"second": 0.0}
    y = [se.render_steady(e, 3000.0, 0.7, "exhaust", dur=4.0).audio.astype(float) for e in ("i4", "boxer4")]
    return man, [recorded(man, i, y[i], 3000.0) for i in (0, 1)]


def test_layers_are_blended_with_equal_cycles_and_in_phase(tmp_path):
    man, clips = layered(tmp_path)
    one = pipeline.build_position(man, "exhaust", clips[:1], 850.0, [3000.0])[0][0]
    both = [lp for lp in pipeline.build_layers(man, "exhaust", clips, 850.0, [3000.0])[0] if lp.rpm == 3000.0]
    assert len(both) == 1 and both[0].sources == ["a", "b"] and both[0].n_cycles == one.n_cycles and len(both[0].audio) == len(one.audio)
    assert np.isclose(np.sqrt(np.mean(both[0].audio ** 2)), np.sqrt(np.mean(one.audio ** 2)), rtol=1e-6)
    under = pipeline.replace(one, audio=np.roll(one.audio, len(one.audio) // one.n_cycles // 3))
    assert np.corrcoef(pipeline.blend(one, under, 0.0).audio, one.audio)[0, 1] > 0.99                        # turned back into phase


def test_a_layer_stands_alone_where_the_main_voice_has_no_loop(tmp_path):
    man, clips = layered(tmp_path)
    clips[0].rpm = np.full(len(clips[0].rpm), 1500.0)
    loops, _ = pipeline.build_layers(man, "exhaust", clips, 850.0, [3000.0])
    assert [(lp.load, lp.rpm, lp.sources) for lp in loops] == [("on", 3000.0, ["b"])]


def test_smooth_tone_brings_back_a_loop_that_stands_out_and_hardly_moves_the_rest(tmp_path):
    from carsynth import position
    from carsynth.testing import synth_engine as se

    man = car(tmp_path, [("a", "exhaust", "hold")], "output: {tone: smooth}")
    rpms = [1500.0, 2000.0, 2500.0, 3000.0, 3500.0, 4000.0, 5000.0, 6000.0]
    truth = [se.render_steady("i4", r, 0.7, "exhaust", dur=2.0).audio.astype(float)[:int(round(24 * 120 / r * pipeline.SR))] for r in rpms]
    loops = [pipeline.Loop("exhaust", "on", r, y, 24, 1.0, 0.0, []) for r, y in zip(rpms, truth)]
    loops[3].audio = position.apply_curve(truth[3], pipeline.SR, np.array([60.0, 400.0, 6000.0]), np.array([-7.0, 0.0, 8.0]))

    def off(i):
        fc, a = position.band_spectrum_db(loops[i].audio, pipeline.SR)
        _, b = position.band_spectrum_db(truth[i], pipeline.SR)
        d = (a - b)[(fc > 60) & (fc < 6000)]
        return float(np.std(d))

    before = off(3)
    pipeline.apply_tones(man, loops)
    assert off(3) < 0.6 * before and max(off(i) for i in range(8) if i != 3) < 2.0
    kept = [lp.audio.copy() for lp in loops]
    man.output.tone = "natural"
    pipeline.apply_tones(man, loops)
    assert all(np.array_equal(lp.audio, k) for lp, k in zip(loops, kept))


def test_a_layer_can_change_its_level_with_the_revs():
    at = ((1000.0, -9.0), (4000.0, 3.0))
    assert [round(pipeline.layer_level(at, r), 6) for r in (500, 1000, 2000, 4000, 7000)] == [-9, -9, -3, 3, 3]
    assert pipeline.layer_level(-3.0, 2000) == -3.0


def test_blended_voices_lose_no_engine_order(tmp_path):
    man, clips = layered(tmp_path)
    a, b = (pipeline.build_position(man, "exhaust", [c], 850.0, [3000.0], {("on", 3000.0): 60})[0][-1] for c in clips)
    unit = lambda lp: pipeline.replace(lp, audio=lp.audio / np.std(lp.audio))
    a, b = unit(a), unit(b)
    both = np.std(a.audio + pipeline.in_step(a, b))
    lines = lambda lp: np.abs(pipeline.cycle_harmonics(lp.audio, lp.n_cycles, pipeline.STEP_HARMONICS))
    got = lines(pipeline.blend(a, b, 0.0)) * both
    assert np.allclose(got, lines(a) + lines(b), rtol=0.02)
    assert np.isclose(np.std(pipeline.in_step(a, b)), 1.0, rtol=0.02)


def test_a_layer_idles_where_the_main_voice_does_and_does_not_set_the_idle(tmp_path):
    from carsynth.testing import synth_engine as se

    man = car(tmp_path, [("a", "exhaust", "idle"), ("b", "exhaust", "idle")], "output: {rpms: [3000]}")
    man.clips[1].layer, man.output.layers = "second", {"second": -6.0}
    man.clips[1].exact = True
    clips = [recorded(man, i, se.render_steady("i4", r, 0.1, "exhaust", dur=4.0).audio.astype(float), r) for i, r in enumerate((860.0, 780.0))]
    assert pipeline.idle_target(man, clips) == 860.0
    loops, _ = pipeline.build_layers(man, "exhaust", clips, 860.0, [3000.0])
    assert [(lp.load, lp.rpm, lp.sources) for lp in loops] == [("any", 860.0, ["a", "b"])]


def test_a_start_ends_at_the_pitch_and_level_of_its_idle():
    from carsynth import oneshots

    t = np.arange(800) * HOP
    rpm = np.where(t < 1.0, np.nan, 850 + 900 * np.exp(-(t - 1.0) / 1.5))
    y = np.random.default_rng(1).standard_normal(int(8 * pipeline.SR)) * 0.1
    cut = oneshots.extract_start(y, pipeline.SR, t, rpm, None, 850.0)
    middle = cut["end_s"] - 0.5 * oneshots.FADE_S
    assert abs(np.interp(middle, t, rpm) / 850.0 - 1.05) < 0.01
    held = y[int((middle - 0.25) * pipeline.SR):int((middle + 0.25) * pipeline.SR)]
    assert abs(cut["settled_rms_db"] - 20 * np.log10(np.std(held))) < 0.3


def test_an_engine_that_catches_below_its_idle_keeps_its_rev():
    from carsynth import oneshots

    t = np.arange(900) * HOP
    rpm = np.where(t < 1.0, np.nan, np.interp(t, [1.0, 2.2, 3.0, 6.0], [500, 700, 1500, 850]))
    cut = oneshots.extract_start(np.random.default_rng(1).standard_normal(int(9 * pipeline.SR)) * 0.1, pipeline.SR, t, rpm, None, 850.0)
    assert 5.5 < cut["end_s"] < 6.5


@pytest.mark.parametrize("later", [[(6.0, 850), (6.3, 3500), (7.5, 850)], [(7.0, 850), (7.01, 1700), (7.1, 1700), (7.11, 850)], [(7.5, 850), (8.0, 905), (8.6, 850)]])
def test_revs_after_the_idle_has_settled_are_not_part_of_the_start(later):
    from carsynth import oneshots

    t = np.arange(1200) * HOP
    at, value = zip((1.0, 1300), (1.4, 1500), (3.0, 850), *later, (12.0, 850))
    rpm = np.where(t < 1.0, np.nan, np.interp(t, at, value))
    cut = oneshots.extract_start(np.random.default_rng(1).standard_normal(12 * pipeline.SR) * 0.1, pipeline.SR, t, rpm, None, 850.0)
    assert 2.8 < cut["end_s"] < 3.4


def test_a_start_keeps_its_jump_and_the_loops_make_room_for_it(tmp_path):
    from carsynth import oneshots

    man = car(tmp_path, [("start", "exhaust", "cold_start")])
    sr, t = pipeline.SR, np.arange(int(8 / HOP)) * HOP
    rpm = np.where(t < 1.5, np.nan, 850 + 900 * np.exp(1.5 - t))
    level = np.interp(np.arange(8 * sr) / sr, [0, 0.7, 0.701, 1.5, 1.51, 2.5, 3.1, 8], [0, 0, 0.02, 0.02, 0.3, 0.3, 0.1, 0.1])
    y = np.random.default_rng(2).standard_normal(8 * sr) * level
    clip = pipeline.replace(recorded(man, 0, y, 850.0), times=t, rpm=rpm)
    idle = lambda: pipeline.Loop("exhaust", "any", 850.0, 0.14 * np.random.default_rng(3).standard_normal(sr), 7, None, None, ["i"])
    loops = [idle()]
    shot = pipeline.extract_oneshots(man, [clip], loops)[0]
    rms = lambda x: 20 * np.log10(np.std(x))
    a = shot.audio
    n, k = int(oneshots.FADE_S * sr), int((1.5 - 0.7 + oneshots.PRE_ROLL_S) * sr)
    assert np.abs(a).max() <= 10 ** (man.output.peak_dbfs / 20) + 1e-9
    assert -pipeline.HEADROOM_DB - 0.01 <= rms(loops[0].audio) - rms(idle().audio) < -1.0
    assert abs(rms(a[-2 * n:-n]) - rms(loops[0].audio) - shot.vs_idle_db) < 1.0
    assert abs(rms(a[k + 2400:k + sr // 2]) - rms(a[-2 * n:-n]) - 9.54) < 0.5 and abs(rms(a[k + 2400:k + sr // 2]) - rms(a[k - sr // 2:k - 2400]) - 23.5) < 0.5


@pytest.mark.parametrize("method", ["preset", "yard"])
def test_a_derived_position_gets_the_start_too(tmp_path, method):
    where = {"preset": "interior", "yard": "exterior"}[method]
    man = car(tmp_path, [("start", "exhaust", "cold_start")], f"derive:\n  - {{position: {where}, from: exhaust, method: {method}}}")
    sr, t = pipeline.SR, np.arange(int(8 / HOP)) * HOP
    rpm = np.where(t < 1.5, np.nan, 850 + 900 * np.exp(1.5 - t))
    y = np.random.default_rng(2).standard_normal(8 * sr) * np.interp(np.arange(8 * sr) / sr, [0, 0.7, 0.701, 1.5, 1.51, 2.5, 3.1, 8], [0, 0, 0.02, 0.02, 0.3, 0.3, 0.1, 0.1])
    clip = pipeline.replace(recorded(man, 0, y, 850.0), times=t, rpm=rpm)
    loops, moves = [pipeline.Loop("exhaust", "any", 850.0, 0.05 * np.random.default_rng(3).standard_normal(sr), 7, None, None, ["i"])], {}
    loops += pipeline.derive_positions(man, loops, moves)[0]
    loops[1].audio = 0.7 * loops[1].audio
    first, second = pipeline.extract_oneshots(man, [clip], loops, moves=moves)
    rms, n = lambda x: 20 * np.log10(np.std(x)), int(0.6 * sr)
    assert (first.position, second.position, len(first.audio)) == ("exhaust", where, len(second.audio))
    assert abs(rms(second.audio[-2 * n:-n]) - rms(loops[1].audio) - second.vs_idle_db) < 1.0
    assert abs(second.audio[-1]) < 1e-6 and np.abs(second.audio).max() <= 10 ** (man.output.peak_dbfs / 20) + 1e-9
    own = pipeline.replace(clip, clip=pipeline.replace(clip.clip, position=where))
    assert [o.position for o in pipeline.extract_oneshots(man, [clip, own], loops, moves=moves)] == ["exhaust", where]


def test_neighbouring_loops_hold_their_first_orders_in_phase():
    n, per = 12, 4000
    x = np.arange(n * per) / per
    wave = lambda *turn: sum(np.cos(2 * np.pi * h * x + p) / h for h, p in zip((2, 3, 4, 6, 8), turn))
    make = lambda load, rpm, *turn: pipeline.Loop("exhaust", load, rpm, wave(*turn), n, None, None, ["a"])
    loops = [make("any", 800.0, 0, 0, 0, 0, 0), make("on", 1000.0, 0, 0, 2.5, 0, 0), make("off", 1000.0, 0, 2.0, 0, 0, 3.0), make("on", 1500.0, 0, 0, -2.5, 1.0, 0)]
    pipeline.align_phases(loops)
    line = [pipeline.cycle_harmonics(lp.audio, n)[np.array([2, 3, 4, 6, 8]) - 1] for lp in loops]
    for a, b, most in ((0, 1, pipeline.PHASE_REACH), (1, 2, 0.0), (1, 3, pipeline.PHASE_REACH)):
        assert np.abs(np.angle(line[a] * np.conj(line[b]))).max() <= most + 0.05
    assert np.allclose(np.abs(line), np.abs(line[0]), rtol=0.02)


def test_a_layer_goes_on_at_the_level_the_main_voice_had(tmp_path):
    from carsynth.testing import synth_engine as se

    man = car(tmp_path, [("a", "exhaust", "hold"), ("b", "exhaust", "pull"), ("c", "exhaust", "pull")], "output: {rpms: [3000, 4000], loads: [on]}")
    for c in man.clips[1:]:
        c.layer = "second"
    man.output.layers = {"second": 0.0}
    y = [se.render_steady("i4", r, 0.7, "exhaust", dur=4.0).audio.astype(float) * g for r, g in ((3000.0, 1.0), (3000.0, 0.1), (4000.0, 0.1))]
    clips = [recorded(man, i, v, r) for i, (v, r) in enumerate(zip(y, (3000.0, 3000.0, 4000.0)))]
    loops, _ = pipeline.build_layers(man, "exhaust", clips, 850.0, [3000.0, 4000.0])
    pipeline.apply_levels(man, loops)
    assert [lp.rpm for lp in loops] == [3000.0, 4000.0] and abs(loops[0].natural_db - loops[1].natural_db) < 6.0


def sine(load, rpm, db):
    return pipeline.Loop("exhaust", load, rpm, 10 ** (db / 20) * np.sin(2 * np.pi * np.arange(4800) / 300), 4, 1.0, None, ["x"])


def test_a_layer_fills_gaps_at_the_level_around_them():
    both = [(sine("on", r, -20), sine("on", r, -6)) for r in (2000.0, 4000.0)] + [(sine("off", r, -35), sine("off", r, g)) for r, g in ((2000.0, -8), (4000.0, -4))]
    gains = pipeline.layer_gains_db(both, [sine("off", 2000.0 * 2 ** 0.5, -35), sine("on", 6000.0, -19), sine("off", 6000.0, -34), sine("any", 800.0, -40)])
    assert np.allclose(gains, [29.0, 14.0, 31.0, 14.0], atol=0.01)


def test_a_layer_that_covers_everything_sets_the_level_over_the_revs(tmp_path, monkeypatch):
    man = car(tmp_path, [("a", "exhaust", "rev"), ("b", "exhaust", "pull")])
    man.clips[1].layer, man.output.layers = "second", {"second": 0.0}
    rungs = [(ld, r) for r in (2000.0, 3000.0, 4000.0, 6000.0) for ld in ("on", "off")]
    level = lambda ld, r: 12 * np.log2(r / 6000) - (15 if ld == "off" else 0)
    monkeypatch.setattr(pipeline, "build_position", lambda man, pos, clips, *_: (
        [sine(ld, r, level(ld, r)) for ld, r in rungs] if clips[0].clip.layer else [sine(ld, r, -6 + r / 2000) for ld, r in rungs if r < 5000], []))
    loops, _ = pipeline.build_layers(man, "exhaust", [recorded(man, i, np.zeros(4800), 3000.0) for i in (0, 1)], 850.0, [r for _, r in rungs])
    pipeline.apply_levels(man, loops)
    got = {(lp.load, lp.rpm): lp.natural_db for lp in loops}
    assert len(got) == 8 and all(abs(got[k] - level(*k)) < 0.1 for k in rungs)


def ladder(tmp_path, monkeypatch, first, second):
    """Levels of the loops after a layer with the loops `second` came under a main voice that has `first`, all of one level."""
    man = car(tmp_path, [("a", "exhaust", "rev"), ("b", "exhaust", "pull")])
    man.clips[1].layer, man.output.layers = "second", {"second": -3.0}
    level = lambda ld, r: 12 * np.log2(r / 6000) - (8 if ld == "off" else 0)
    monkeypatch.setattr(pipeline, "build_position", lambda man, pos, clips, *_: ([sine(ld, r, level(ld, r) if clips[0].clip.layer else -10) for ld, r in (second if clips[0].clip.layer else first)], []))
    loops, notes = pipeline.build_layers(man, "exhaust", [recorded(man, i, np.zeros(4800), 3000.0) for i in (0, 1)], 850.0, [])
    pipeline.apply_levels(man, loops)
    return {(lp.load, lp.rpm): (lp.natural_db, level(lp.load, lp.rpm)) for lp in loops}, notes


@pytest.mark.parametrize("lacks", [("any", 1250.0), ("off", 1500.0), ("on", 3000.0)])
def test_one_loop_the_layer_lacks_does_not_flatten_the_level_over_the_revs(tmp_path, monkeypatch, lacks):
    revs = [(ld, r) for r in (1500.0, 2000.0, 3000.0, 4000.0) for ld in ("on", "off")]
    first = [("any", 850.0), ("any", 1250.0)] + revs
    second = [("any", 850.0)] + revs + [("on", 5000.0), ("on", 6000.0)]
    got, notes = ladder(tmp_path, monkeypatch, first, [k for k in second if k != lacks])
    assert len(got) == 12 and not notes
    assert all(abs(is_ - should) < (0.1 if k in second and k != lacks else 5.0) for k, (is_, should) in got.items())


def test_a_layer_without_an_idle_that_sets_the_level_says_so(tmp_path, monkeypatch):
    revs = [("on", r) for r in (1500.0, 2000.0, 3000.0, 4000.0)]
    got, notes = ladder(tmp_path, monkeypatch, [("any", 850.0)] + revs, revs + [("on", 6000.0)])
    assert any("has no idle" in n for n in notes) and got["any", 850.0][0] < -20


def test_simulated_clips_of_a_layer_keep_their_levels_when_matched(tmp_path):
    from carsynth.testing import synth_engine as se

    man = car(tmp_path, [(n, "exhaust", "pull") for n in "abcd"], "output: {rpms: [2000, 4000], match_recordings: true}")
    y = [se.render_steady("i4", r, 0.7, "exhaust", dur=4.0).audio.astype(float) for r in (2000.0, 4000.0)]
    for c, name in zip(man.clips[2:], ("sim low", "sim high")):
        c.layer, c.setup, c.exact = "sim", name, True
    clips = [recorded(man, i, v, r) for i, (v, r) in enumerate(((y[0], 2000.0), (0.2 * y[1], 4000.0), (0.3 * y[0], 2000.0), (0.5 * y[1], 4000.0)))]
    out, _ = pipeline.match_recordings(man, "exhaust", clips)
    db = lambda t: 20 * np.log10(np.std(t.y))
    assert abs((db(out[3]) - db(out[2])) - (db(clips[3]) - db(clips[2]))) < 0.01
    assert abs(db(out[2]) - db(clips[2])) > 0.5


def test_volumes_follow_the_ear_and_keep_a_share_of_the_real_range():
    def tone(load, rpm, hz, natural):
        y = np.sin(2 * np.pi * hz * np.arange(pipeline.SR) / pipeline.SR)
        return pipeline.Loop("exhaust", load, rpm, 0.2 * y, 8, 1.0, 0.0, ["x"], natural_db=natural)

    loops = [tone("any", 800.0, 50, -20.0), tone("on", 3000.0, 1000, -10.0), tone("on", 6000.0, 1000, 0.0)]
    shot = pipeline.OneShot("exhaust", "start", np.zeros(10), "s", vs_idle_db=-6.0, idle_rpm=800.0)
    pipeline.set_volumes(loops, [shot])
    db = [20 * np.log10(lp.volume) for lp in loops]
    assert max(x.volume for x in [*loops, shot]) == 1.0
    assert abs((db[2] - db[1]) - 10 * pipeline.VOLUME_SHARE) < 0.05
    deaf = 30.2                                                  # dB by which the ear takes 50 Hz as quieter than 1 kHz
    assert abs((db[2] - db[0]) - (pipeline.VOLUME_SHARE * (20 + deaf) - deaf)) < 0.2
    assert abs(shot.volume / loops[0].volume - 1.995) < 0.01


def test_a_yard_keeps_the_loop_seamless_and_its_tilt(good_loop):
    from carsynth import position, quality

    y, n = good_loop
    far = position.yard(y)
    assert len(far) == len(y) and quality.seam_metrics(far, pipeline.SR)["seam_flux_ratio"] < quality.SEAM_WARN
    fc, a = position.band_spectrum_db(y, pipeline.SR)
    _, b = position.band_spectrum_db(far, pipeline.SR)
    low, high = (fc > 80) & (fc < 400), (fc > 1500) & (fc < 6000)
    assert abs(np.mean((b - a)[low]) - np.mean((b - a)[high])) < 8.0


def test_an_eq_is_laid_over_the_recordings(tmp_path):
    man, clips = layered(tmp_path)
    man.output.eq = ((500.0, 0.0), (1000.0, 6.0))
    from carsynth import position
    fc, a = position.band_spectrum_db(clips[0].y, pipeline.SR)
    _, b = position.band_spectrum_db(pipeline.equalised(man, clips)[0].y, pipeline.SR)
    assert np.allclose((b - a)[fc < 350], 0.0, atol=0.3) and np.allclose((b - a)[(fc > 1300) & (fc < 8000)], 6.0, atol=0.3)


@pytest.mark.parametrize("output", ["sample_rate: 22050", "export: [source]"])
def test_loops_stay_below_full_scale_at_the_rate_they_are_written_at(tmp_path, output):
    man = car(tmp_path, [("a", "exhaust", "idle")], "output: {peak_dbfs: 0, " + output + "}")
    y = np.sign(np.sin(2 * np.pi * 100.3 * np.arange(pipeline.SR) / pipeline.SR + 0.1))      # square edges overshoot when resampled
    loops = [pipeline.Loop("exhaust", "on", 3000.0, y, 25, 1.0, 0.0, ["x"])]
    pipeline.apply_levels(man, loops)
    assert np.abs(pipeline.export._resample_loop(loops[0].audio, pipeline.SR, 22050 if "rate" in output else 44100)).max() <= 1.0


def test_a_draft_is_made_only_for_a_moving_clip_whose_track_is_in_doubt(tmp_path, monkeypatch):
    man = car(tmp_path, [("revs", "exhaust", "rev"), ("still", "exhaust", "idle")])
    monkeypatch.setattr(pipeline.rpm_tracker, "draft_guide", lambda *_: (np.arange(100) * 0.02, np.full(100, 2000.0)))
    file = tmp_path / "work" / "revs.guide.yaml"

    def draft(name="revs", conf=1.0, doubts=(), **clip):
        tr = tracked(man, name, flat(2000, 2))
        tr.conf[:], tr.clip = conf, dataclasses.replace(tr.clip, **clip)
        tr.doubts = pipeline.clip_warnings(man, tr)[1] + list(doubts)
        return pipeline.draft_guide(man, tr)

    ambiguous = pipeline.rpm_tracker._warnings({"alternatives": [{"extra_cost": 0.0, "rpm_factor": 0.5}]}, {"kind": "rev"})
    assert draft() == [] and not file.exists()
    assert draft(conf=0.6) and file.exists()
    assert draft() == [] and not file.exists()                      # one that is no longer called for goes
    assert draft(doubts=ambiguous)
    assert draft(rpm_min=1000.0, rpm_max=1200.0) and draft(rpm_min=1800.0, rpm_max=2200.0) == []
    given = {"anchors": [(0.5, 2100.0), (60.0, 9000.0)]}            # the second lies past the end of the clip
    points = draft(conf=0.6, **given)
    assert [0.5, 2100.0] in points and points[-1][0] < 2.1
    for settled in ({"guide": True, **given}, {"exact": True, **given}, {"checked": True}):
        assert draft(doubts=ambiguous, **settled) == []
    assert draft("still", doubts=ambiguous) == []


def test_a_draft_can_be_pasted_as_a_guide_and_changes_no_loop(tmp_path, monkeypatch):
    import soundfile as sf
    import yaml

    from carsynth.testing import synth_engine as se

    r = se.render_case("boxer4", "rev", "interior", seed=2, peaks=(0.5, 0.9))
    (tmp_path / "raw").mkdir()
    sf.write(tmp_path / "raw" / "revs.wav", r.audio.astype(np.float32), se.SR)
    spec = ("car: {name: Test Car}\nengine: {layout: boxer4, idle_rpm: 800, redline_rpm: 6800}\n"
            "output: {rpms: [1500, 3000]}\nclips:\n  - file: raw/revs.wav\n    position: interior\n    kind: rev\n    trim: [0.30041, 5.5]\n")
    (tmp_path / "car.yaml").write_text(spec)
    file = tmp_path / "work" / "revs.guide.yaml"
    res = pipeline.build(manifest.load(tmp_path), tmp_path / "with")
    assert file.exists() and f"work/{file.name}" in (tmp_path / "with" / "report.html").read_text()
    monkeypatch.setattr(pipeline, "DRAFT_KINDS", ())
    text = file.read_text()
    without = pipeline.build(manifest.load(tmp_path), tmp_path / "without")
    assert not file.exists() and f"work/{file.name}" not in (tmp_path / "without" / "report.html").read_text()
    names = sorted(p.name for p in (tmp_path / "with" / "loops").rglob("*.wav"))
    assert names and names == sorted(p.name for p in (tmp_path / "without" / "loops").rglob("*.wav"))
    for a in (tmp_path / "with" / "loops").rglob("*.wav"):
        assert a.read_bytes() == (tmp_path / "without" / a.relative_to(tmp_path / "with")).read_bytes()
    assert [(lp.grade, lp.reasons) for lp in res["loops"]] == [(lp.grade, lp.reasons) for lp in without["loops"]]
    (tmp_path / "car.yaml").write_text(spec + text)
    clip = manifest.load(tmp_path).clips[0]
    assert clip.guide and clip.anchors == [tuple(p) for p in yaml.safe_load(text)["anchors"]]
    at, value = np.array(clip.anchors).T
    assert (np.abs(value / r.rpm[(at * se.SR).astype(int)] - 1.0) < 0.05).mean() > 0.9
