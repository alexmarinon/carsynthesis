import pytest

from carsynth import manifest


@pytest.mark.parametrize("text,expected", [
    ("exhaust rev", ("exhaust", "rev")),
    ("Engine bay idle.mp3", ("engine_bay", "idle")),
    ("cold-start_exhaust", ("exhaust", "cold_start")),
    ("driver seat idle", ("interior", "idle")),
    ("inside slow sweep", ("interior", "sweep")),
    ("rev limiter rear", ("exhaust", "limiter")),
    ("IMG_2231", (None, None)),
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
