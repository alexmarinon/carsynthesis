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
