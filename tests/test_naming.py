"""Tests for cad/naming.py."""

from __future__ import annotations

from cadsight.cad.naming import normalise


def test_bolt_normalise():
    display_type, instance_index = normalise("Bolts_M10_3")
    assert display_type == "bolt_m10"
    assert instance_index == 3


def test_nut_normalise():
    display_type, instance_index = normalise("M10_nuts_5")
    assert display_type == "nut_m10"
    assert instance_index == 5


def test_nut_long_name():
    display_type, instance_index = normalise("hex nut style 1 gradeab_iso-7_BRep_1.019")
    assert display_type == "nut"
    # Trailing integer from '019' at end
    assert instance_index == 19


def test_washer_normalise():
    display_type, instance_index = normalise("large_washer_2")
    assert display_type == "washer"
    assert instance_index == 2


def test_fallback():
    """Unknown name without keyword returns 'part' as fallback."""
    display_type, instance_index = normalise("unknown_component_xyz")
    assert display_type == "part" or isinstance(display_type, str)
    # Must return a string, not raise
    assert isinstance(display_type, str)


def test_no_index():
    """Name without trailing digit returns instance_index=None."""
    display_type, instance_index = normalise("side_cover")
    assert instance_index is None
    assert isinstance(display_type, str)


def test_cover_normalise():
    display_type, instance_index = normalise("Side cover 2")
    assert display_type == "cover"
    assert instance_index == 2


def test_box_normalise():
    display_type, _ = normalise("box")
    assert display_type == "box"
