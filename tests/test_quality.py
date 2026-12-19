import numpy as np

from carsynth import quality

SR = 48000


def test_good_loop_grades_a(good_loop):
    loop, n_cycles = good_loop
    m = quality.measure(loop * 0.3, SR, 3000.0, n_cycles)
    assert abs(m["rpm_err_pct"]) < 0.05 and m["seam"] < 1.8
    assert quality.grade(m, 2.0, 0.02) == ("A", [])


def test_click_at_the_seam_is_caught(good_loop):
    loop, n_cycles = good_loop
    bad = np.roll(loop, 0).copy()
    bad[-200:] *= np.linspace(1, -1, 200)
    m = quality.measure(bad * 0.3, SR, 3000.0, n_cycles)
    g, reasons = quality.grade(m, 2.0, 0.02)
    assert g in "BC" and any("seam" in r for r in reasons)


def test_wrong_pitch_is_caught(good_loop):
    loop, n_cycles = good_loop
    m = quality.measure(loop * 0.3, SR, 3000.0 * 1.012, n_cycles)
    g, reasons = quality.grade(m, 2.0, 0.02)
    assert g == "C" and any("pitch" in r or "whole number" in r for r in reasons)


def test_thin_source_and_derived_downgrade(good_loop):
    loop, n_cycles = good_loop
    m = quality.measure(loop * 0.3, SR, 3000.0, n_cycles)
    assert quality.grade(m, 0.1, 0.02)[0] == "B"
    assert quality.grade(m, 2.0, 0.02, derived=True)[0] == "B"
    assert quality.grade(m, 2.0, 0.2)[0] == "B"


def test_unchecked_flagged_source_downgrades(good_loop):
    loop, n_cycles = good_loop
    m = quality.measure(loop * 0.3, SR, 3000.0, n_cycles)
    g, reasons = quality.grade(m, 2.0, 0.02, unchecked=["revs.mp3"])
    assert g == "B" and any("revs.mp3" in r for r in reasons)
    assert quality.grade(m, 2.0, 0.02, unchecked=[]) == ("A", [])


def test_few_distinct_cycles_and_other_direction_downgrade(good_loop):
    loop, n_cycles = good_loop
    m = quality.measure(loop * 0.3, SR, 3000.0, n_cycles)
    g, reasons = quality.grade(m, 2.0, 0.02, distinct_cycles=3)
    assert g == "B" and any("3 different engine cycles" in r for r in reasons)
    assert quality.grade(m, 2.0, 0.02, other_direction=0.5)[0] == "B"
    g, reasons = quality.grade(m, 2.0, 0.02, other_direction=0.8)
    assert g == "B" and any("other throttle state" in r for r in reasons)
    assert quality.grade(m, 2.0, 0.02, distinct_cycles=40, other_direction=0.2) == ("A", [])
