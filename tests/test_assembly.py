"""Unit tests for real/assembly.py.

All tests run without GPU or model weights using mock model objects.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from cadsight.errors import AlignmentError
from cadsight.real.assembly import (
    AssemblyLocaliser,
    hu_moment_distance,
    mask_centroid,
    pixel_iou,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def config():
    """Return the default config."""
    from cadsight.config import load_config

    return load_config()


def _make_rect_mask(canvas_hw: tuple[int, int], y0: int, x0: int, y1: int, x1: int) -> np.ndarray:
    """Create a boolean mask with a filled rectangle."""
    mask = np.zeros(canvas_hw, dtype=bool)
    mask[y0:y1, x0:x1] = True
    return mask


# get_registry is imported inside method bodies, so patch its source.
_REGISTRY_PATCH = "cadsight.models.registry.get_registry"


def _make_registry_mock(owl_boxes: list[dict], sam_masks: list[np.ndarray]) -> MagicMock:
    """Build a mock registry that returns controlled OWLv2 and SAM2 responses.

    Args:
        owl_boxes: List of detection dicts returned by owlv2.detect().
        sam_masks: List of bool masks, one per box, returned by sam2.predict_box().

    Returns:
        Mock registry object.
    """
    owl_mock = MagicMock()
    owl_mock.detect.return_value = owl_boxes

    sam_mock = MagicMock()
    sam_mock.predict_box.side_effect = sam_masks

    registry_mock = MagicMock()
    registry_mock.get.side_effect = lambda name: owl_mock if name == "owlv2" else sam_mock
    return registry_mock


# ---------------------------------------------------------------------------
# Helper function tests
# ---------------------------------------------------------------------------


def test_pixel_iou_identical() -> None:
    """pixel_iou of identical masks is 1.0."""
    mask = _make_rect_mask((100, 100), 10, 10, 90, 90)
    assert pixel_iou(mask, mask) == pytest.approx(1.0)


def test_pixel_iou_no_overlap() -> None:
    """pixel_iou of non-overlapping masks is 0.0."""
    a = _make_rect_mask((100, 100), 0, 0, 40, 40)
    b = _make_rect_mask((100, 100), 60, 60, 100, 100)
    assert pixel_iou(a, b) == pytest.approx(0.0)


def test_hu_moment_identical() -> None:
    """hu_moment_distance of identical masks is 0.0."""
    mask = _make_rect_mask((100, 100), 10, 10, 90, 90)
    assert hu_moment_distance(mask, mask) == pytest.approx(0.0, abs=1e-6)


def test_mask_centroid_centre() -> None:
    """mask_centroid of a symmetric mask returns the geometric centre."""
    mask = _make_rect_mask((100, 100), 25, 25, 75, 75)
    cx, cy = mask_centroid(mask)
    assert cx == pytest.approx(49.5, abs=0.6)
    assert cy == pytest.approx(49.5, abs=0.6)


def test_mask_centroid_empty() -> None:
    """mask_centroid of an empty mask returns (0.0, 0.0)."""
    mask = np.zeros((50, 50), dtype=bool)
    assert mask_centroid(mask) == (0.0, 0.0)


# ---------------------------------------------------------------------------
# AssemblyLocaliser tests
# ---------------------------------------------------------------------------


def test_localise_scores_best_mask(config) -> None:
    """localise() picks the mask with highest composite score."""
    cad_sil = _make_rect_mask((200, 200), 20, 20, 180, 180)
    real_image = np.zeros((200, 200, 3), dtype=np.uint8)

    good_mask = _make_rect_mask((200, 200), 25, 25, 175, 175)
    bad_mask = _make_rect_mask((200, 200), 0, 0, 30, 30)

    owl_boxes = [
        {"box_xyxy": [25, 25, 175, 175], "score": 0.9, "label": "assembly"},
        {"box_xyxy": [0, 0, 30, 30], "score": 0.8, "label": "assembly"},
    ]
    registry_mock = _make_registry_mock(owl_boxes, [good_mask, bad_mask])

    localiser = AssemblyLocaliser()
    with patch(_REGISTRY_PATCH, return_value=registry_mock):
        best_mask, _ = localiser.localise(real_image, cad_sil, config)

    assert pixel_iou(best_mask, good_mask) == pytest.approx(1.0)


def test_localise_low_score_raises(config) -> None:
    """localise() raises AlignmentError when no mask meets min_silhouette_score."""
    cad_sil = _make_rect_mask((200, 200), 150, 150, 200, 200)
    real_image = np.zeros((200, 200, 3), dtype=np.uint8)

    bad_mask_1 = _make_rect_mask((200, 200), 0, 0, 20, 20)
    bad_mask_2 = _make_rect_mask((200, 200), 0, 0, 25, 25)

    owl_boxes = [
        {"box_xyxy": [0, 0, 20, 20], "score": 0.7, "label": "assembly"},
        {"box_xyxy": [0, 0, 25, 25], "score": 0.6, "label": "assembly"},
    ]
    registry_mock = _make_registry_mock(owl_boxes, [bad_mask_1, bad_mask_2])

    from cadsight.config import LocaliserConfig

    patched_config = MagicMock()
    patched_config.localiser = LocaliserConfig(
        prompts=config.localiser.prompts,
        min_silhouette_score=0.99,
    )

    localiser = AssemblyLocaliser()
    with (
        patch(_REGISTRY_PATCH, return_value=registry_mock),
        pytest.raises(AlignmentError, match="below threshold"),
    ):
        localiser.localise(real_image, cad_sil, patched_config)


def test_localise_no_owl_detections_raises(config) -> None:
    """localise() raises AlignmentError when OWLv2 returns no detections."""
    cad_sil = _make_rect_mask((100, 100), 10, 10, 90, 90)
    real_image = np.zeros((100, 100, 3), dtype=np.uint8)

    owl_mock = MagicMock()
    owl_mock.detect.return_value = []
    registry_mock = MagicMock()
    registry_mock.get.return_value = owl_mock

    localiser = AssemblyLocaliser()
    with (
        patch(_REGISTRY_PATCH, return_value=registry_mock),
        pytest.raises(AlignmentError, match="no candidate boxes"),
    ):
        localiser.localise(real_image, cad_sil, config)


def test_localise_from_box(config) -> None:
    """localise_from_box() returns the SAM2 mask for a given box."""
    real_image = np.zeros((100, 100, 3), dtype=np.uint8)
    expected_mask = _make_rect_mask((100, 100), 10, 10, 90, 90)

    sam_mock = MagicMock()
    sam_mock.predict_box.return_value = expected_mask
    registry_mock = MagicMock()
    registry_mock.get.return_value = sam_mock

    localiser = AssemblyLocaliser()
    with patch(_REGISTRY_PATCH, return_value=registry_mock):
        result = localiser.localise_from_box(real_image, (10, 10, 90, 90), config)

    np.testing.assert_array_equal(result, expected_mask)


def test_localise_from_box_empty_raises(config) -> None:
    """localise_from_box() raises AlignmentError when SAM2 returns all-False mask."""
    real_image = np.zeros((100, 100, 3), dtype=np.uint8)
    empty_mask = np.zeros((100, 100), dtype=bool)

    sam_mock = MagicMock()
    sam_mock.predict_box.return_value = empty_mask
    registry_mock = MagicMock()
    registry_mock.get.return_value = sam_mock

    localiser = AssemblyLocaliser()
    with (
        patch(_REGISTRY_PATCH, return_value=registry_mock),
        pytest.raises(AlignmentError, match="empty mask"),
    ):
        localiser.localise_from_box(real_image, (10, 10, 90, 90), config)
