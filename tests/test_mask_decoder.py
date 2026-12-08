"""Tests for cad/mask_decoder.py."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from cadsight.cad.mask_decoder import decode_mask
from cadsight.errors import MaskDecodeError
from cadsight.schemas import JsonPart


def _make_parts(stencil_values: list[int]) -> list[JsonPart]:
    return [JsonPart(name=f"part_{sv}", stencil_value=sv, node_id="0") for sv in stencil_values]


def _write_mask(array: np.ndarray, tmp_path: Path, name: str = "mask.bmp") -> Path:
    path = tmp_path / name
    cv2.imwrite(str(path), array)
    return path


def test_single_channel_encoding(tmp_path, synthetic_single_channel_mask, sample_json_parts):
    """Single-channel mask decodes to correct stencil values."""
    path = _write_mask(synthetic_single_channel_mask, tmp_path)
    h, w = synthetic_single_channel_mask.shape
    result = decode_mask(path, sample_json_parts, (h, w))
    assert result.encoding_name == "single_channel"
    # Verify each stencil value present
    for part in sample_json_parts:
        assert (result.stencil_map == part.stencil_value).any()


def test_rgb_channel_encoding(tmp_path, synthetic_rgb_mask, sample_json_parts):
    """RGB mask with stencils in one channel decodes correctly."""
    path = _write_mask(synthetic_rgb_mask, tmp_path)
    h, w = synthetic_rgb_mask.shape[:2]
    result = decode_mask(path, sample_json_parts, (h, w))
    # Should detect channel_R (index 2 in BGR)
    assert "channel" in result.encoding_name
    for part in sample_json_parts:
        assert (result.stencil_map == part.stencil_value).any()


def test_packed_rgb_encoding(tmp_path):
    """Mask with stencil IDs packed as R + 256*G + 65536*B decodes correctly."""
    # Use a stencil value > 255 to force packed RGB
    stencil_value = 258  # 2 + 1*256 = R=2, G=1, B=0
    parts = _make_parts([stencil_value])

    h, w = 50, 50
    mask_bgr = np.zeros((h, w, 3), dtype=np.uint8)
    # packed: sv = R + 256*G + 65536*B
    # 258 = 2 + 1*256 -> R=2, G=1, B=0 (in BGR: B=0, G=1, R=2)
    mask_bgr[10:30, 10:30, 2] = 2  # R channel (idx 2 in BGR)
    mask_bgr[10:30, 10:30, 1] = 1  # G channel

    path = _write_mask(mask_bgr, tmp_path)
    result = decode_mask(path, parts, (h, w))
    assert result.encoding_name == "packed_rgb"
    assert (result.stencil_map == stencil_value).any()


def test_aspect_ratio_mismatch_raises(tmp_path, synthetic_single_channel_mask, sample_json_parts):
    """Mask with wrong aspect ratio raises MaskDecodeError."""
    path = _write_mask(synthetic_single_channel_mask, tmp_path)
    # Provide a render_size with a very different aspect ratio
    with pytest.raises(MaskDecodeError, match="aspect ratio"):
        decode_mask(path, sample_json_parts, (100, 300))  # 1:3 vs 2:3


def test_fewer_than_50pct_ids_raises(tmp_path):
    """Mask where <50% of JSON IDs appear raises MaskDecodeError."""
    # JSON has 10 parts but mask contains only 1 stencil value
    parts = _make_parts(list(range(1, 11)))
    mask = np.zeros((50, 50), dtype=np.uint8)
    mask[10:20, 10:20] = 1  # Only stencil 1 present (1/10 = 10% < 50%)

    path = _write_mask(mask, tmp_path)
    with pytest.raises(MaskDecodeError):
        decode_mask(path, parts, (50, 50))


def test_resize_uses_nearest_neighbour(tmp_path, sample_json_parts):
    """After resize, all pixel values are still exact integer stencil values."""
    h, w = 50, 75  # original mask size
    mask = np.zeros((h, w), dtype=np.uint8)
    for i, part in enumerate(sample_json_parts):
        x = i * 10
        mask[5:20, x : x + 8] = part.stencil_value

    path = _write_mask(mask, tmp_path)

    # Resize to double the size
    result = decode_mask(path, sample_json_parts, (100, 150))
    unique_vals = set(result.stencil_map.flat)
    expected_vals = {0} | {p.stencil_value for p in sample_json_parts}
    # All values must be from the expected set (no interpolated fractions)
    assert unique_vals.issubset(expected_vals)
