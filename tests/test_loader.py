"""Tests for io/loader.py."""

from __future__ import annotations

import json

import numpy as np
import pytest

from cadsight.errors import InputError
from cadsight.io.loader import load_case
from cadsight.schemas import CaseInputs


def test_load_case_01(case_01_dir):
    inputs = load_case(case_01_dir)
    assert isinstance(inputs, CaseInputs)
    assert inputs.case_id == "case_01"
    assert inputs.json_path.exists()
    assert inputs.mask_path.exists()
    assert inputs.render_path.exists()
    assert len(inputs.photo_paths) > 0
    assert all(p.exists() for p in inputs.photo_paths)
    assert len(inputs.parts) > 0


def test_load_case_02(case_02_dir):
    # Case 2 declares '0000_00.bmp' but the actual file is 'Mask_00_00.bmp'.
    # Loader must resolve this via the single-BMP fallback or normalised match.
    inputs = load_case(case_02_dir)
    assert isinstance(inputs, CaseInputs)
    assert inputs.mask_path.exists()
    assert inputs.mask_path.suffix.lower() == ".bmp"
    assert len(inputs.parts) > 0


def test_mask_resolution_exact(tmp_path):
    """When the exact filename exists, it is returned directly."""
    # Create a minimal case directory
    case_dir = tmp_path / "case_exact"
    real_dir = case_dir / "real"
    real_dir.mkdir(parents=True)

    # JSON that declares 'my_mask.bmp'
    parts_data = [{"NodeId": "0", "Name": "box", "StencilValue": 1}]
    json_data = {"my_mask.bmp": parts_data}
    (case_dir / "0000.json").write_text(json.dumps(json_data))

    # Create mask, render, and photo
    import cv2

    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[10:50, 10:50] = 1
    cv2.imwrite(str(case_dir / "my_mask.bmp"), mask)

    render = np.zeros((100, 100, 3), dtype=np.uint8)
    cv2.imwrite(str(case_dir / "render.png"), render)

    photo = np.zeros((100, 100, 3), dtype=np.uint8)
    cv2.imwrite(str(real_dir / "photo.png"), photo)

    inputs = load_case(case_dir)
    assert inputs.mask_path.name == "my_mask.bmp"


def test_mask_resolution_single_bmp(tmp_path, caplog):
    """When one BMP exists but its name differs, it is used with a warning."""
    import logging

    case_dir = tmp_path / "case_single_bmp"
    real_dir = case_dir / "real"
    real_dir.mkdir(parents=True)

    # JSON that declares 'declared_mask.bmp' but actual file is 'actual_mask.bmp'
    parts_data = [{"NodeId": "0", "Name": "box", "StencilValue": 1}]
    json_data = {"declared_mask.bmp": parts_data}
    (case_dir / "0000.json").write_text(json.dumps(json_data))

    import cv2

    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[10:50, 10:50] = 1
    cv2.imwrite(str(case_dir / "actual_mask.bmp"), mask)

    render = np.zeros((100, 100, 3), dtype=np.uint8)
    cv2.imwrite(str(case_dir / "render.png"), render)

    photo = np.zeros((100, 100, 3), dtype=np.uint8)
    cv2.imwrite(str(real_dir / "photo.png"), photo)

    with caplog.at_level(logging.WARNING, logger="cadsight"):
        inputs = load_case(case_dir)

    assert inputs.mask_path.name == "actual_mask.bmp"
    assert any("mismatch" in record.message.lower() for record in caplog.records)


def test_missing_json_raises(tmp_path):
    """Missing JSON raises InputError."""
    case_dir = tmp_path / "case_no_json"
    case_dir.mkdir()
    with pytest.raises(InputError, match="No JSON file"):
        load_case(case_dir)
