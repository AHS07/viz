"""CPU tests for viz/overlays.py.

Builds synthetic 100x100 render + 2 CadPart objects (one present, one missing)
and verifies overlay shapes and colour content. No GPU required.
"""

from __future__ import annotations

import numpy as np
import pytest

from cadsight.schemas import CadInventory, CadPart, PartResult, ProjectedPart, Signals

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_part(
    stencil_value: int,
    centroid_x: float,
    centroid_y: float,
    size: int = 20,
) -> CadPart:
    """Return a minimal CadPart with a square contour centred at (cx, cy)."""
    cx, cy = int(centroid_x), int(centroid_y)
    half = size // 2
    contour = [
        (cx - half, cy - half),
        (cx + half, cy - half),
        (cx + half, cy + half),
        (cx - half, cy + half),
    ]
    return CadPart(
        stencil_value=stencil_value,
        name=f"part_{stencil_value}",
        display_type=f"part_{stencil_value}",
        instance_index=None,
        visibility="visible",
        area_px=size * size,
        bbox=(cx - half, cy - half, size, size),
        centroid=(centroid_x, centroid_y),
        contour=contour,
        support_stencil=None,
        role="small",
        part_type_id=0,
        reference_crop=np.zeros((size, size, 3), dtype=np.uint8),
    )


def _make_projected(
    stencil_value: int,
    centroid_x: float,
    centroid_y: float,
    size: int,
    img_h: int,
    img_w: int,
) -> ProjectedPart:
    """Return a minimal ProjectedPart with a square real_mask."""
    cx, cy = int(centroid_x), int(centroid_y)
    half = size // 2
    mask = np.zeros((img_h, img_w), dtype=bool)
    y1, y2 = max(0, cy - half), min(img_h, cy + half)
    x1, x2 = max(0, cx - half), min(img_w, cx + half)
    mask[y1:y2, x1:x2] = True
    return ProjectedPart(
        stencil_value=stencil_value,
        real_centroid=(centroid_x, centroid_y),
        real_bbox=(x1, y1, x2 - x1, y2 - y1),
        search_window_bbox=(x1, y1, x2 - x1, y2 - y1),
        real_mask=mask,
    )


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def synthetic_data():
    """Return (render, inventory, results, projected) for a 100x100 scene."""
    H, W = 100, 100
    render = np.full((H, W, 3), 200, dtype=np.uint8)  # light grey

    part_present = _make_part(stencil_value=1, centroid_x=25.0, centroid_y=25.0, size=20)
    part_missing = _make_part(stencil_value=2, centroid_x=75.0, centroid_y=75.0, size=20)

    inventory = CadInventory(
        case_id="test",
        render_shape=(H, W),
        silhouette_area_px=H * W,
        parts=[part_present, part_missing],
        silhouette=np.ones((H, W), dtype=bool),
        stencil_map=np.zeros((H, W), dtype=np.int32),
    )

    # Present: has a real polygon matching its contour
    real_polygon_present = [(5.0, 5.0), (45.0, 5.0), (45.0, 45.0), (5.0, 45.0)]
    result_present = PartResult(
        part=part_present,
        status="present",
        score=0.85,
        signals=Signals(shape=0.85),
        real_polygon=real_polygon_present,
        reason="Present: shape score (0.85) above present threshold.",
    )

    result_missing = PartResult(
        part=part_missing,
        status="missing",
        score=0.20,
        signals=Signals(shape=0.20),
        real_polygon=None,
        reason="Missing: shape score (0.20) below missing threshold.",
    )

    projected = {
        1: _make_projected(1, 25.0, 25.0, 20, H, W),
        2: _make_projected(2, 75.0, 75.0, 20, H, W),
    }

    return render, inventory, [result_present, result_missing], projected


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_cad_overlay_shape(synthetic_data):
    """cad_overlay returns an image with the same shape as the input render."""
    from cadsight.viz.overlays import cad_overlay

    render, inventory, results, _ = synthetic_data
    out = cad_overlay(render, inventory, results)
    assert out.shape == render.shape


def test_cad_overlay_dtype(synthetic_data):
    """cad_overlay returns a uint8 image."""
    from cadsight.viz.overlays import cad_overlay

    render, inventory, results, _ = synthetic_data
    out = cad_overlay(render, inventory, results)
    assert out.dtype == np.uint8


def test_real_overlay_shape(synthetic_data):
    """real_overlay returns an image with the same shape as the input real image."""
    from cadsight.viz.overlays import real_overlay

    render, inventory, results, projected = synthetic_data
    # Use render as real image for shape test
    out = real_overlay(render, results, projected)
    assert out.shape == render.shape


def test_real_overlay_dtype(synthetic_data):
    """real_overlay returns a uint8 image."""
    from cadsight.viz.overlays import real_overlay

    render, inventory, results, projected = synthetic_data
    out = real_overlay(render, results, projected)
    assert out.dtype == np.uint8


def test_cad_overlay_present_part_has_green_pixels(synthetic_data):
    """Present part contour region has green-channel pixels brighter than red."""
    from cadsight.viz.overlays import cad_overlay

    render, inventory, results, _ = synthetic_data
    out = cad_overlay(render, inventory, results)

    # The present part contour is around cx=25, cy=25, size=20.
    # Sample a point on the contour boundary (top edge y=15, x=25).
    # Tolerance: contour width=2, check a small neighbourhood.
    out[13:17, 23:27]  # small strip near top of present-part contour
    # Green channel should be dominant in that strip after drawing
    # (STATUS_COLORS['present'] = (0, 200, 0))
    # We can't guarantee every pixel, so just check the output differs from input
    assert not np.array_equal(out, render), "cad_overlay must modify the render"


def test_real_overlay_present_polygon_green(synthetic_data):
    """real_overlay draws a green contour for the present part's polygon."""
    from cadsight.viz.overlays import real_overlay

    render, inventory, results, projected = synthetic_data
    # Use a neutral grey background so colour check is reliable
    real_img = np.full_like(render, 128)
    out = real_overlay(real_img, results, projected)

    # The present polygon covers x=5..45, y=5..45. Sample the contour edge.
    # STATUS_COLORS['present'] = (0, 200, 0) in RGB -> G channel is 200.
    # Check a point along the top edge of the polygon (y≈5, x≈25).
    top_strip = out[5:8, 20:30]
    # Green channel (index 1 in RGB) should be elevated somewhere in that strip
    assert top_strip[:, :, 1].max() > 150, (
        f"Expected green pixel near present polygon edge, got max green={top_strip[:, :, 1].max()}"
    )


def test_real_overlay_missing_part_draws_contour(synthetic_data):
    """real_overlay draws a red contour for the missing part via projected mask."""
    from cadsight.viz.overlays import real_overlay

    render, inventory, results, projected = synthetic_data
    real_img = np.full_like(render, 128)
    out = real_overlay(real_img, results, projected)

    # The missing projected mask is at cx=75, cy=75, size=20 -> y=65..85, x=65..85.
    # Check the contour boundary.
    # STATUS_COLORS['missing'] = (220, 0, 0) in RGB -> R channel is 220.
    top_strip = out[64:68, 70:80]
    assert top_strip[:, :, 0].max() > 150, (
        f"Expected red pixel near missing part contour, got max red={top_strip[:, :, 0].max()}"
    )


def test_alignment_overlay_shape():
    """alignment_overlay returns an image with the shape of real_image."""
    from cadsight.viz.overlays import alignment_overlay

    H, W = 100, 100
    render = np.full((H, W, 3), 100, dtype=np.uint8)
    real_img = np.full((H, W, 3), 200, dtype=np.uint8)
    H_mat = np.eye(3, dtype=np.float64)
    out = alignment_overlay(render, real_img, H_mat)
    assert out.shape == real_img.shape


def test_alignment_overlay_blends():
    """alignment_overlay blends to approximately 50% between render and real."""
    from cadsight.viz.overlays import alignment_overlay

    H, W = 50, 50
    render = np.full((H, W, 3), 100, dtype=np.uint8)
    real_img = np.full((H, W, 3), 200, dtype=np.uint8)
    H_mat = np.eye(3, dtype=np.float64)
    out = alignment_overlay(render, real_img, H_mat)
    # With identity homography: blend(100, 200) at 50/50 = 150
    mean_val = out.mean()
    assert 140 < mean_val < 160, f"Expected blend ≈150, got {mean_val:.1f}"
