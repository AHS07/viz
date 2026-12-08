"""Shared pytest fixtures for CADSight tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from cadsight.schemas import JsonPart


@pytest.fixture
def sample_json_parts() -> list[JsonPart]:
    """A list of JsonPart with known stencil values 1-5."""
    return [
        JsonPart(name="box", stencil_value=1, node_id="0"),
        JsonPart(name="cover", stencil_value=2, node_id="0"),
        JsonPart(name="bolt_1", stencil_value=3, node_id="0"),
        JsonPart(name="washer_1", stencil_value=4, node_id="0"),
        JsonPart(name="nut_1", stencil_value=5, node_id="0"),
    ]


@pytest.fixture
def synthetic_single_channel_mask(sample_json_parts) -> np.ndarray:
    """2D grayscale mask with stencil values placed in distinct regions."""
    h, w = 100, 150
    mask = np.zeros((h, w), dtype=np.uint8)
    # Place each part in a 20x20 block
    for i, part in enumerate(sample_json_parts):
        x = (i % 5) * 30
        y = (i // 5) * 30
        mask[y : y + 20, x : x + 20] = part.stencil_value
    return mask


@pytest.fixture
def synthetic_rgb_mask(sample_json_parts) -> np.ndarray:
    """3-channel mask with stencil values placed in the red (index 2) channel (BGR)."""
    h, w = 100, 150
    mask = np.zeros((h, w, 3), dtype=np.uint8)
    for i, part in enumerate(sample_json_parts):
        x = (i % 5) * 30
        y = (i // 5) * 30
        # In BGR: channel 2 = R; use channel 2 to hold stencil values
        mask[y : y + 20, x : x + 20, 2] = part.stencil_value
    return mask


@pytest.fixture
def render_image() -> np.ndarray:
    """A random 100x150x3 uint8 render image."""
    rng = np.random.default_rng(42)
    return rng.integers(0, 256, (100, 150, 3), dtype=np.uint8)


@pytest.fixture
def case_01_dir() -> Path:
    return Path(__file__).parent.parent / "data" / "cases" / "case_01"


@pytest.fixture
def case_02_dir() -> Path:
    return Path(__file__).parent.parent / "data" / "cases" / "case_02"
