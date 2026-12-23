import numpy as np
import pytest
import soundfile as sf

from carsynth import manifest


@pytest.mark.parametrize("text,expected", [
    ("exhaust rev", ("exhaust", "rev")),
    ("Engine bay idle.mp3", ("engine_bay", "idle")),
    ("cold-start_exhaust", ("exhaust", "cold_start")),
    ("driver seat idle", ("interior", "idle")),
    ("inside slow sweep", ("interior", "sweep")),
    ("rev limiter rear", ("exhaust", "limiter")),
    ("IMG_2231", (None, None)),
    ("interior rear seat idle", ("interior", "idle")),
    ("inside engine bay idle", (None, "idle")),
    ("engine rev exhaust", ("exhaust", "rev")),
    ("intake throttle body idle", ("intake", "idle")),
    ("exhaust revlimiter", ("exhaust", "limiter")),
    ("exhaust revs to limiter", ("exhaust", "limiter")),
    ("exhaust slow revs", ("exhaust", "sweep")),
    ("exhaust idle then revs", ("exhaust", "rev")),
    ("cold start then idle exhaust", ("exhaust", "cold_start")),
    ("idle after start, exhaust", ("exhaust", "idle")),
    ("exhaust start", ("exhaust", "cold_start")),
    ("exhaust steady idle", ("exhaust", None)),
    ("interior driving steady 3000", ("interior", None)),
    ("interior - throttle held at 3000", ("interior", "hold")),
    ("rear seats idle", ("interior", "idle")),
    ("rear bench idle", (None, "idle")),
    ("rear idle", ("exhaust", "idle")),
    ("exhaust from inside", (None, None)),
    ("in car park idle", (None, "idle")),
    ("outside temp -5 cold start", (None, "cold_start")),
    ("engine off coasting", (None, None)),
    ("engine start", ("engine_bay", "cold_start")),
    ("exhaust rolling start 60-130", ("exhaust", None)),
    ("stop start traffic interior", ("interior", None)),
    ("light throttle 2000rpm exhaust", ("exhaust", None)),
    ("reversing out of garage", (None, None)),
    ("Holden VE SS exhaust", ("exhaust", None)),
    ("idler pulley noise", (None, None)),
    ("exhaust idle on ramps", ("exhaust", "idle")),
    ("dyno pull exhaust", ("exhaust", "sweep")),
    ("pull away from lights interior", ("interior", None)),
    ("idle to redline exhaust", ("exhaust", None)),
    ("speed limiter 250 onboard", ("interior", None)),
    ("steady revs exhaust", ("exhaust", "hold")),
    ("interior revs held at 3000", ("interior", "hold")),
    ("exhaust_hold_3000_then_revs", ("exhaust", None)),
    ("exhaust hold at 3000 then a few revs", ("exhaust", None)),
    ("exhaust steady revs then revs", ("exhaust", None)),
    ("exhaust_steady_revs_then_blips", ("exhaust", None)),
    ("exhaust_blips_then_steady_revs_3000", ("exhaust", None)),
    ("interior_cold_start_then_idle", ("interior", "cold_start")),
    ("exhaust 3000 revs", ("exhaust", None)),
    ("ExhaustIdle", ("exhaust", "idle")),
    ("interior2", ("interior", None)),
    ("driver's seat idle", ("interior", "idle")),
])
def test_guess_labels(text, expected):
    assert manifest.guess_labels(text) == expected


def write_car(tmp_path, body):
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw" / "a.mp3").write_bytes(b"x")
    (tmp_path / "car.yaml").write_text(body)
    return tmp_path


GOOD = """
car: {name: Test Car}
engine: {layout: v8_cross, idle_rpm: 700, redline_rpm: 6500}
clips:
  - {file: raw/a.mp3, position: exhaust, kind: rev, rpm_hint: {max: 6000}, anchors: [[1.5, 3000]]}
"""


def test_load_good(tmp_path):
    man = manifest.load(write_car(tmp_path, GOOD))
    assert man.slug == "test_car"
    assert man.engine.cylinders == 8 and man.engine.cycle_revs == 2.0
    assert man.clips[0].rpm_max == 6000 and man.clips[0].anchors == [(1.5, 3000.0)]
    assert man.clips[0].checked is False
    assert manifest.load(tmp_path / "car.yaml").clips[0].use is True
    assert man.output.loads == ("on", "off") and man.output.rpms == "auto"


@pytest.mark.parametrize("old,new,needle", [
    ("position: exhaust", "position: boot", "position 'boot'"),
    ("kind: rev", "kind: vroom", "kind 'vroom'"),
    ("layout: v8_cross", "layout: v9", "engine.layout"),
    ("raw/a.mp3", "raw/missing.mp3", "file not found"),
    ("idle_rpm: 700", "idle_rpm: 9000", "implausible"),
    ("rpm_hint: {max: 6000}", "rpm_hint: [2800, 3200]", "rpm_hint"),
    ("rpm_hint: {max: 6000}", "rpm_hint: {min: 4000, max: 3000}", "min below max"),
    ("rpm_hint: {max: 6000}", "rpm_max: 6000", "unknown key"),
    ("anchors: [[1.5, 3000]]", "anchors: [1.5, 3000]", "anchors"),
    ("anchors: [[1.5, 3000]]", "anchors: [[1.5, 0]]", "RPM above 0"),
    ("anchors: [[1.5, 3000]]", "anchors: [[1.5, 3000]], trim: [2.0, 9.0]", "outside trim"),
    ("anchors: [[1.5, 3000]]", "anchor: [[1.5, 3000]]", "unknown key"),
    ("clips:", "output: {format: ogg}\nclips:", "seamless"),
    ("clips:", "output: {positions: [boot]}\nclips:", "output.positions"),
    ("clips:", "output: {loop_second: [1, 2]}\nclips:", "unknown key"),
    ("clips:", "derive: [{position: intake, from: exhaust, method: preset}]\nclips:", "no preset"),
    ("car: {name: Test Car}", "car: {name: 'Test", "not valid YAML"),
    ("anchors: [[1.5, 3000]]", "trim: [2, .inf]", "trim must be"),
    ("kind: rev,", "kind: rev, use: false,", "no recording to use"),
    ("clips:", "clips: []\nclips:", "line 5: 'clips' is written twice"),
    ("kind: rev,", "kind: rev, trim: [1, 5], trim: [2, 5],", "'trim' is written twice"),
])
def test_load_rejects(tmp_path, old, new, needle):
    with pytest.raises(manifest.ManifestError, match=needle):
        manifest.load(write_car(tmp_path, GOOD.replace(old, new)))


def test_draft_round_trips(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "exhaust revs.mp3").write_bytes(b"x")
    (raw / "IMG_0001.mp3").write_bytes(b"x")
    text = manifest.draft(tmp_path, "My Car", "i4", 850, 7000)
    assert text.count("TODO") == 2
    (tmp_path / "car.yaml").write_text(text.replace("TODO", "exhaust", 1).replace("TODO", "idle", 1))
    man = manifest.load(tmp_path)
    assert [c.kind for c in man.clips] == ["idle", "rev"]


def test_checked_flag(tmp_path):
    man = manifest.load(write_car(tmp_path, GOOD.replace("kind: rev,", "kind: rev, checked: true,")))
    assert man.clips[0].checked is True


def test_single_values_are_accepted_as_lists(tmp_path):
    man = manifest.load(write_car(tmp_path, GOOD.replace("clips:", "output: {positions: exhaust, loads: 'on'}\nclips:")))
    assert man.output.positions == ["exhaust"] and man.output.loads == ("on",)


def test_draft_quotes_awkward_names(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "exhaust idle #2.mp3").write_bytes(b"x")
    (raw / "interior idle \U0001F697.m4a").write_bytes(b"x")
    (tmp_path / "car.yaml").write_text(manifest.draft(tmp_path, "'67 Mustang: GT #2 \U0001F525", "v8_cross", 700, 6000), encoding="utf-8")
    man = manifest.load(tmp_path)
    assert man.name == "'67 Mustang: GT #2 \U0001F525"
    assert sorted(c.file for c in man.clips) == ["raw/exhaust idle #2.mp3", "raw/interior idle \U0001F697.m4a"]


def test_clip_start_is_the_trim_start(tmp_path):
    man = manifest.load(write_car(tmp_path, GOOD.replace("anchors: [[1.5, 3000]]", "anchors: [[2.5, 3000]], trim: [2.0, 9.0]")))
    assert man.clips[0].start == 2.0 and man.clips[0].anchors == [(2.5, 3000.0)]


def test_names_without_latin_letters_keep_distinct_ids(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    names = ["\u0432\u044b\u0445\u043b\u043e\u043f \u0445\u043e\u043b\u043e\u0441\u0442\u043e\u0439.mp3",
             "\u0441\u0430\u043b\u043e\u043d \u0445\u043e\u043b\u043e\u0441\u0442\u043e\u0439.mp3", "---.mp3"]
    for name in names:
        (raw / name).write_bytes(b"x")
    text = manifest.draft(tmp_path, "\u041b\u0430\u0434\u0430 \u041d\u0438\u0432\u0430", "i4", 850, 7000)
    (tmp_path / "car.yaml").write_text(text.replace("position: TODO", "position: exhaust").replace("kind: TODO", "kind: idle"),
                                       encoding="utf-8")
    man = manifest.load(tmp_path)
    ids = [c.id for c in man.clips]
    assert man.slug == "lada_niva" and "vykhlop_kholostoy" in ids and "salon_kholostoy" in ids
    assert len(set(ids)) == 3 and all(ids)
    assert manifest.slugify("\u2014") == "car"


def test_clashing_file_names_are_named(tmp_path):
    body = GOOD + "  - {file: 'raw/A!.mp3', position: exhaust, kind: idle}\n"
    write_car(tmp_path, body)
    (tmp_path / "raw" / "A!.mp3").write_bytes(b"x")
    with pytest.raises(manifest.ManifestError, match="raw/a.mp3 and raw/A!.mp3"):
        manifest.load(tmp_path)


def test_draft_leaves_out_files_that_are_not_recordings(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    for name in ("exhaust idle.mp3", "notes.txt", "photo.JPG"):
        (raw / name).write_bytes(b"x")
    text = manifest.draft(tmp_path, "My Car", "i4", 850, 7000)
    assert "exhaust idle.mp3" in text and "notes.txt" not in text and "photo" not in text


def test_an_idle_named_cold_or_fast_is_drafted_with_an_rpm_hint_to_fill_in(tmp_path):
    (tmp_path / "raw").mkdir()
    for name in ("interior cold idle.mp3", "exhaust idle.mp3", "exhaust fast revs.mp3", "bay_high-idle.mp3"):
        (tmp_path / "raw" / name).write_bytes(b"x")
    text = manifest.draft(tmp_path, "Car", "i4", 850, 7000)
    blocks = text.split("  - file: ")[1:]
    assert ["rpm_hint: {min: TODO, max: TODO}" in b for b in blocks] == [True, False, False, True]
    (tmp_path / "car.yaml").write_text(text.replace("position: TODO", "position: engine_bay"))
    with pytest.raises(manifest.ManifestError, match="rpm_hint"):
        manifest.load(tmp_path)
    assert manifest.fast_idle_word("warming up, idle") == "warming up" and manifest.fast_idle_word("idle, coldest day") is None


def test_new_reports_a_missing_or_empty_source_folder(tmp_path, capsys):
    from carsynth import cli

    base = ["--name", "My Car", "--layout", "i4", "--idle", "850", "--redline", "7000"]
    assert cli.main(["new", str(tmp_path / "a"), *base, "--from", str(tmp_path / "nowhere")]) == 2
    assert "no such folder" in capsys.readouterr().err and not (tmp_path / "a").exists()
    (tmp_path / "phone" / "export").mkdir(parents=True)
    (tmp_path / "phone" / "export" / "exhaust idle.mp3").write_bytes(b"x")
    assert cli.main(["new", str(tmp_path / "b"), *base, "--from", str(tmp_path / "phone")]) == 0
    out = capsys.readouterr().out
    assert "No recordings found" in out and "not searched: export" in out
    assert cli.main(["check", str(tmp_path / "b")]) == 2
    assert "no recording to use" in capsys.readouterr().err
    sf.write(tmp_path / "phone" / "rear seat idle.wav", np.zeros(4800, np.float32), 48000)
    (tmp_path / "phone" / "Thumbs.db").write_bytes(b"x")
    (tmp_path / "phone" / "exhaust idle.sfk").write_bytes(b"peaks")
    assert cli.main(["new", str(tmp_path / "b"), *base, "--force", "--from", str(tmp_path / "phone")]) == 0
    out = capsys.readouterr().out
    assert "check every one" in out and "not searched: export" in out
    assert "no audio found in them: Thumbs.db, exhaust idle.sfk" in out
    text = (tmp_path / "b" / "car.yaml").read_text()
    assert "position: interior" in text and text.count("- file:") == 1


def test_a_key_written_twice_under_a_merge_key_is_refused(tmp_path):
    clip = "  - {<<: {position: interior, position: exhaust}, file: raw/a.mp3, kind: idle}\n"
    with pytest.raises(manifest.ManifestError, match="'position' is written twice"):
        manifest.load(write_car(tmp_path, GOOD + clip))


def test_an_id_does_not_depend_on_how_the_name_is_normalised_and_stays_short():
    import unicodedata
    name = "\u30ac\u30ec\u30fc\u30b8 \u30a2\u30a4\u30c9\u30ea\u30f3\u30b0"
    assert manifest._ascii_id(unicodedata.normalize("NFD", name)) == manifest._ascii_id(name) == "gareji_aidoringu"
    long_a, long_b = manifest._ascii_id("\u6392\u6c14" * 60 + "a"), manifest._ascii_id("\u6392\u6c14" * 60 + "b")
    assert len(long_a) <= manifest.ID_MAX and long_a != long_b


PARTS = """
car: {name: Test Car}
engine: {layout: v8_cross, idle_rpm: 700, redline_rpm: 6500}
clips:
  - {file: raw/a.mp3, position: exhaust, kind: cold_start, trim: [10, 15]}
"""


def test_a_recording_listed_more_than_once_is_read_as_parts_with_ids_and_labels_of_their_own(tmp_path):
    body = PARTS + ("  - {file: raw/a.mp3, position: exhaust, kind: idle, trim: [15, 25.5]}\n"
                    "  - {file: ./raw/a.mp3, position: exterior, kind: driving, trim: [26, 30], anchors: [[27, 1500]]}\n")
    man = manifest.load(write_car(tmp_path, body))
    assert [c.id for c in man.clips] == ["a_10_15s", "a_15_25p5s", "a_26_30s"]
    assert [c.label for c in man.clips] == ["raw/a.mp3 [10-15 s]", "raw/a.mp3 [15-25.5 s]", "./raw/a.mp3 [26-30 s]"]
    assert man.clips[2].anchors == [(27.0, 1500.0)] and man.clips[2].start == 26.0
    (tmp_path / "car.yaml").write_text(PARTS)
    alone = manifest.load(tmp_path).clips[0]
    assert (alone.id, alone.label, alone.shared) == ("a", "raw/a.mp3", False)


@pytest.mark.parametrize("second,needle", [
    ("{file: raw/a.mp3, position: exhaust, kind: idle}", "listed 2 times"),
    ("{file: raw/a.mp3, position: exhaust, kind: idle, trim: [14.5, 20]}", "overlap"),
    ("{file: raw/a.mp3, position: exhaust, kind: idle, trim: [2, 11]}", "overlap"),
    ("{file: raw/a.mp3, position: exhaust, kind: idle, trim: []}", "trim must be"),
])
def test_parts_of_one_recording_need_a_trim_each_and_may_not_overlap(tmp_path, second, needle):
    write_car(tmp_path, PARTS + "  - " + second + "\n")
    with pytest.raises(manifest.ManifestError, match=needle):
        manifest.load(tmp_path)


def test_parts_whose_times_differ_only_in_where_the_point_sits_keep_distinct_ids(tmp_path):
    body = PARTS.replace("trim: [10, 15]", "trim: [5.5, 10]") + "  - {file: raw/a.mp3, position: exhaust, kind: idle, trim: [5, 5.1]}\n"
    assert [c.id for c in manifest.load(write_car(tmp_path, body)).clips] == ["a_5p5_10s", "a_5_5p1s"]


def test_guide_is_read_and_needs_anchors(tmp_path):
    man = manifest.load(write_car(tmp_path, GOOD.replace("anchors: [[1.5, 3000]]", "anchors: [[1.5, 3000]], guide: true")))
    assert man.clips[0].guide is True
    (tmp_path / "car.yaml").write_text(GOOD)
    assert manifest.load(tmp_path).clips[0].guide is False
    (tmp_path / "car.yaml").write_text(GOOD.replace(", anchors: [[1.5, 3000]]", ", guide: true"))
    with pytest.raises(manifest.ManifestError, match="guide: true needs anchors"):
        manifest.load(tmp_path)


def test_setup_and_match_recordings_are_read(tmp_path):
    man = manifest.load(write_car(tmp_path, GOOD.replace("kind: rev,", "kind: rev, setup: phone at the kerb,") + "output: {match_recordings: true}\n"))
    assert man.output.match_recordings is True and man.clips[0].recorded_as == "phone at the kerb"
    (tmp_path / "car.yaml").write_text(GOOD)
    man = manifest.load(tmp_path)
    assert man.output.match_recordings is False and man.clips[0].recorded_as == "raw/a.mp3"
    (tmp_path / "car.yaml").write_text(GOOD.replace("kind: rev,", "kind: rev, setup: 0,"))
    assert manifest.load(tmp_path).clips[0].recorded_as == "0"
    for bad in ("no", "[a, b]", "''"):
        (tmp_path / "car.yaml").write_text(GOOD.replace("kind: rev,", f"kind: rev, setup: {bad},"))
        with pytest.raises(manifest.ManifestError, match="setup is a name"):
            manifest.load(tmp_path)
    for name in ("a.mp3", "raw/a.mp3"):
        (tmp_path / "car.yaml").write_text(GOOD + f"output: {{match_recordings: [{name}]}}\n")
        assert manifest.load(tmp_path).output.match_recordings == ("raw/a.mp3",)
    for bad, why in (("raw/a.mp3", "true, false or a list"), ("[b.mp3]", "no recording is called"), ("[]", "the list is empty")):
        (tmp_path / "car.yaml").write_text(GOOD + f"output: {{match_recordings: {bad}}}\n")
        with pytest.raises(manifest.ManifestError, match=why):
            manifest.load(tmp_path)


def test_layers_need_a_level_and_clips_and_tone_is_one_of_two(tmp_path):
    body = GOOD.replace("kind: rev,", "kind: rev, layer: second,")
    man = manifest.load(write_car(tmp_path, body + "output: {layers: {second: -3}, tone: smooth}\n"))
    assert man.output.layers == {"second": -3.0} and man.clips[0].layer == "second" and man.output.tone == "smooth"
    for text, why in ((body, "every layer needs both"), (GOOD + "output: {layers: {second: -3}}\n", "every layer needs both"),
                      (body + "output: {layers: {second: loud}}\n", "level against the main voice"), (GOOD + "output: {tone: warm}\n", "output.tone")):
        (tmp_path / "car.yaml").write_text(text)
        with pytest.raises(manifest.ManifestError, match=why):
            manifest.load(tmp_path)


def test_layer_levels_by_rpm_variety_and_eq(tmp_path):
    body = GOOD.replace("kind: rev,", "kind: rev, layer: second,")
    out = manifest.load(write_car(tmp_path, body + "output: {layers: {second: {4000: 0, 1000: -9}}, variety: 1.5, eq: {3000: 4, 1000: 0}}\n")).output
    assert out.layers == {"second": ((1000.0, -9.0), (4000.0, 0.0))} and out.variety_s == 1.5 and out.eq == ((1000.0, 0.0), (3000.0, 4.0))
    for bad in ("layers: {second: {}}", "layers: {second: {0: -3}}", "layers: {second: -3}, variety: 99", "layers: {second: -3}, eq: {1000: 90}"):
        (tmp_path / "car.yaml").write_text(body + "output: {" + bad + "}\n")
        with pytest.raises(manifest.ManifestError, match="output.layers must give"):
            manifest.load(tmp_path)
