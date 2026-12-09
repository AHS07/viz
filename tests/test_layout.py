"""Unit tests for align/layout.py.

All tests run without GPU or model weights (pure geometry only).
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from cadsight.align.layout import fit_layout, order_corners, warped_iou
from cadsight.config import AlignConfig, load_config
from cadsight.errors import AlignmentError

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def config():
    """Return the default config with min_corner_iou lowered for synthetic tests."""
    cfg = load_config()
    # Synthetic rectangles score well but may not reach 0.85; use a relaxed value.
    cfg.align = AlignConfig(
        use_refinement=cfg.align.use_refinement,
        min_inliers=cfg.align.min_inliers,
        min_corner_iou=0.70,
        min_alignment_conf=0.50,
    )
    return cfg


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def _make_rect_mask(canvas_hw: tuple[int, int], inset: int) -> np.ndarray:
    """Create a boolean mask with a filled rectangle inset from edges."""
    h, w = canvas_hw
    mask = np.zeros((h, w), dtype=bool)
    mask[inset : h - inset, inset : w - inset] = True
    return mask


def test_corner_extraction_rectangle(config) -> None:
    """fit_layout on two clean rectangles returns a valid 3x3 homography with IoU > 0.7."""
    cad_sil = _make_rect_mask((300, 300), inset=50)
    real_sil = _make_rect_mask((300, 300), inset=40)

    H, method, confidence = fit_layout(cad_sil, real_sil, config)

    assert H is not None
    assert H.shape == (3, 3)
    assert confidence > 0.7, f"Expected confidence > 0.7, got {confidence:.4f}"


def test_rotation_ambiguity(config) -> None:
    """Affine fallback picks rotation with IoU > 0.7 for a 90-degree rotated near-square."""
    # CAD: landscape rectangle 200x180 on a 400x400 canvas
    cad_sil = np.zeros((400, 400), dtype=bool)
    cad_sil[100:280, 100:300] = True  # 180 rows x 200 cols

    # Real: same rectangle rotated 90 degrees (portrait)
    real_sil = np.zeros((400, 400), dtype=bool)
    real_sil[100:300, 110:290] = True  # 200 rows x 180 cols

    H, method, confidence = fit_layout(cad_sil, real_sil, config)

    warped_result = cv2.warpPerspective(
        cad_sil.astype(np.uint8), H, (400, 400), flags=cv2.INTER_NEAREST
    ).astype(bool)
    intersection = int(np.logical_and(warped_result, real_sil).sum())
    union = int(np.logical_or(warped_result, real_sil).sum())
    iou = intersection / union if union > 0 else 0.0
    assert iou > 0.7, f"Expected IoU > 0.7 after correct rotation, got {iou:.4f}"


def test_confidence_gate(config) -> None:
    """fit_layout raises AlignmentError when min_alignment_conf cannot be met.

    Sets min_alignment_conf=1.01, which is above the maximum possible IoU (1.0),
    so the gate will always fire regardless of the shapes or homography.
    """
    cad_sil = _make_rect_mask((300, 300), inset=50)
    real_sil = _make_rect_mask((300, 300), inset=50)

    # Threshold above maximum possible value -- must always raise.
    strict_config = load_config()
    strict_config.align = AlignConfig(
        use_refinement=False,
        min_inliers=config.align.min_inliers,
        min_corner_iou=0.01,
        min_alignment_conf=1.01,
    )

    with pytest.raises(AlignmentError):
        fit_layout(cad_sil, real_sil, strict_config)


def test_corner_ordering() -> None:
    """order_corners arranges 4 points as TL, TR, BR, BL."""
    pts = np.array(
        [
            [300, 100],  # top-right
            [100, 100],  # top-left
            [100, 300],  # bottom-left
            [300, 300],  # bottom-right
        ],
        dtype=np.float64,
    )
    ordered = order_corners(pts)
    assert ordered.shape == (4, 2)
    assert ordered[0, 0] == pytest.approx(100.0) and ordered[0, 1] == pytest.approx(100.0)
    assert ordered[1, 0] == pytest.approx(300.0) and ordered[1, 1] == pytest.approx(100.0)
    assert ordered[2, 0] == pytest.approx(300.0) and ordered[2, 1] == pytest.approx(300.0)
    assert ordered[3, 0] == pytest.approx(100.0) and ordered[3, 1] == pytest.approx(300.0)


def test_warped_iou_identity() -> None:
    """warped_iou with identity homography returns ~1.0 for a non-trivial mask."""
    mask = np.zeros((100, 100), dtype=bool)
    mask[20:80, 20:80] = True
    H = np.eye(3, dtype=np.float64)
    iou = warped_iou(mask, H, mask)
    assert iou == pytest.approx(1.0, abs=1e-6)
