"""Tests for cad/inventory.py."""

from __future__ import annotations

import uuid
from pathlib import Path

import numpy as np

from cadsight.cad.inventory import build_inventory
from cadsight.schemas import JsonPart


def _make_stencil_map(height: int, width: int, regions: dict[int, tuple]) -> np.ndarray:
    """Build a stencil map with rectangular regions per stencil value.

    Args:
        height: Map height.
        width: Map width.
        regions: {stencil_value: (x, y, w, h)} rectangles.
    """
    smap = np.zeros((height, width), dtype=np.int32)
    for sv, (x, y, w, h) in regions.items():
        smap[y : y + h, x : x + w] = sv
    return smap


def _make_render(height: int, width: int) -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.integers(0, 256, (height, width, 3), dtype=np.uint8)


def test_visible_part():
    """Part with enough pixels is marked visible."""
    smap = _make_stencil_map(200, 200, {1: (0, 0, 100, 100), 2: (100, 0, 100, 100)})
    parts = [
        JsonPart(name="large", stencil_value=1, node_id="0"),
        JsonPart(name="medium", stencil_value=2, node_id="0"),
    ]
    render = _make_render(200, 200)
    inventory = build_inventory(smap, parts, render, "test")

    for part in inventory.parts:
        assert part.visibility == "visible"
        assert part.area_px > 0


def test_not_verifiable_part():
    """Part with 0 pixels is marked not_verifiable."""
    smap = _make_stencil_map(200, 200, {1: (0, 0, 100, 100)})
    # Part 2 not in stencil map (0 pixels)
    parts = [
        JsonPart(name="visible_part", stencil_value=1, node_id="0"),
        JsonPart(name="hidden_part", stencil_value=2, node_id="0"),
    ]
    render = _make_render(200, 200)
    inventory = build_inventory(smap, parts, render, "test")

    part_map = {p.stencil_value: p for p in inventory.parts}
    assert part_map[1].visibility == "visible"
    assert part_map[2].visibility == "not_verifiable"


def test_role_large():
    """Part with area >= large_area_ratio * silhouette_area is large."""
    # Give part 1 half the total area: ratio = 0.5 >= 0.10
    smap = _make_stencil_map(100, 100, {1: (0, 0, 100, 50)})
    parts = [JsonPart(name="bigpart", stencil_value=1, node_id="0")]
    render = _make_render(100, 100)
    inventory = build_inventory(smap, parts, render, "test")
    assert inventory.parts[0].role == "large"


def test_role_small():
    """Part with area < large_area_ratio * silhouette_area is small."""
    # Give part 1 a tiny region, rest is part 2
    smap = _make_stencil_map(
        200,
        200,
        {
            1: (0, 0, 4, 4),  # 16 px
            2: (10, 0, 190, 200),  # most of the image
        },
    )
    parts = [
        JsonPart(name="tiny", stencil_value=1, node_id="0"),
        JsonPart(name="large", stencil_value=2, node_id="0"),
    ]
    render = _make_render(200, 200)
    inventory = build_inventory(smap, parts, render, "test")
    part_map = {p.stencil_value: p for p in inventory.parts}
    assert part_map[1].role == "small"


def test_role_from_geometry_not_name():
    """Role must not depend on the part name.

    Two parts with identical geometry but names that suggest different sizes
    must receive the same role.
    """
    # Both parts occupy exactly the same fraction of the silhouette
    smap = _make_stencil_map(
        200,
        200,
        {
            1: (0, 0, 10, 10),  # 100 px
            2: (20, 0, 10, 10),  # 100 px
            3: (40, 0, 180, 200),  # rest (silhouette anchor)
        },
    )
    # Part 1 named "cover_plate" (sounds large), part 2 named "bolt_m10" (sounds small)
    parts = [
        JsonPart(name="cover_plate", stencil_value=1, node_id="0"),
        JsonPart(name="bolt_m10", stencil_value=2, node_id="0"),
        JsonPart(name="box", stencil_value=3, node_id="0"),
    ]
    render = _make_render(200, 200)
    inventory = build_inventory(smap, parts, render, "test")
    part_map = {p.stencil_value: p for p in inventory.parts}
    # Parts 1 and 2 have identical areas; they must have the same role
    assert part_map[1].role == part_map[2].role


def test_renamed_parts():
    """Replacing all part names with random UUIDs must not change geometry or visibility.

    This is the critical name-agnostic test: inventory must be identical whether
    part names are real or random strings.
    """
    smap = _make_stencil_map(
        200,
        200,
        {
            1: (0, 0, 80, 80),
            2: (90, 0, 60, 60),
            3: (160, 0, 40, 40),
        },
    )
    render = _make_render(200, 200)

    real_parts = [
        JsonPart(name="box", stencil_value=1, node_id="0"),
        JsonPart(name="cover_plate", stencil_value=2, node_id="0"),
        JsonPart(name="bolt_m10", stencil_value=3, node_id="0"),
    ]
    uuid_parts = [
        JsonPart(name=str(uuid.uuid4()), stencil_value=p.stencil_value, node_id=p.node_id)
        for p in real_parts
    ]

    inv_real = build_inventory(smap, real_parts, render, "test_real")
    inv_uuid = build_inventory(smap, uuid_parts, render, "test_uuid")

    real_map = {p.stencil_value: p for p in inv_real.parts}
    uuid_map = {p.stencil_value: p for p in inv_uuid.parts}

    for sv in [1, 2, 3]:
        rp = real_map[sv]
        up = uuid_map[sv]
        assert rp.area_px == up.area_px, f"sv={sv} area_px differs"
        assert rp.bbox == up.bbox, f"sv={sv} bbox differs"
        assert rp.centroid == up.centroid, f"sv={sv} centroid differs"
        assert rp.visibility == up.visibility, f"sv={sv} visibility differs"
        assert rp.role == up.role, f"sv={sv} role differs"
        assert rp.support_stencil == up.support_stencil, f"sv={sv} support_stencil differs"


def test_support_stencil():
    """A small part surrounded by another part has correct support_stencil."""
    # Part 2 (small) is entirely inside part 1 (large) region, with part 1 surrounding
    smap = np.zeros((100, 100), dtype=np.int32)
    # Part 1: big outer region (with a hole where part 2 sits)
    smap[10:90, 10:90] = 1
    # Part 2: small inner region
    smap[40:60, 40:60] = 2

    parts = [
        JsonPart(name="outer", stencil_value=1, node_id="0"),
        JsonPart(name="inner", stencil_value=2, node_id="0"),
    ]
    render = _make_render(100, 100)
    inventory = build_inventory(smap, parts, render, "test")

    part_map = {p.stencil_value: p for p in inventory.parts}
    # Part 2 is surrounded by part 1
    assert part_map[2].support_stencil == 1


def test_part_type_id_is_none():
    """All parts have part_type_id = None in Phase 1."""
    smap = _make_stencil_map(100, 100, {1: (0, 0, 50, 50), 2: (50, 0, 50, 50)})
    parts = [
        JsonPart(name="a", stencil_value=1, node_id="0"),
        JsonPart(name="b", stencil_value=2, node_id="0"),
    ]
    render = _make_render(100, 100)
    inventory = build_inventory(smap, parts, render, "test")
    for part in inventory.parts:
        assert part.part_type_id is None


def test_no_naming_import():
    """cad/inventory.py must not import from cad.naming."""
    inventory_path = Path(__file__).parent.parent / "src" / "cadsight" / "cad" / "inventory.py"
    source = inventory_path.read_text(encoding="utf-8")

    forbidden = [
        "from cadsight.cad.naming",
        "from cadsight.cad import naming",
        "import cadsight.cad.naming",
        "from .naming",
        "import naming",
    ]
    for pattern in forbidden:
        assert pattern not in source, f"inventory.py contains forbidden import: '{pattern}'"
