"""Pydantic v2 data models for all inter-stage data in CADSight.

All stage inputs and outputs use these models. Never pass raw dicts between stages.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field


class JsonPart(BaseModel):
    """One part entry from the CAD JSON file."""

    name: str
    stencil_value: int
    node_id: str


class CaseInputs(BaseModel):
    """Resolved file paths for one case."""

    model_config = {"arbitrary_types_allowed": True}

    case_id: str
    json_path: Path
    mask_path: Path
    render_path: Path
    photo_paths: list[Path]
    parts: list[JsonPart]


class CadPart(BaseModel):
    """One part from the CAD inventory."""

    model_config = {"arbitrary_types_allowed": True}

    stencil_value: int
    name: str
    display_type: str
    instance_index: int | None
    visibility: Literal["visible", "not_verifiable"]
    area_px: int
    bbox: tuple[int, int, int, int]  # x, y, w, h in CAD space
    centroid: tuple[float, float]  # x, y in CAD space
    contour: list[tuple[int, int]]  # list of (x, y) points
    support_stencil: int | None  # stencil value of the part this sits on
    role: Literal["large", "small"]
    part_type_id: int | None  # None in Phase 1, populated in Phase 4
    reference_crop: np.ndarray | None = Field(default=None)  # shape (H, W, 3), uint8


class CadInventory(BaseModel):
    """Complete CAD inventory for one case."""

    model_config = {"arbitrary_types_allowed": True}

    case_id: str
    render_shape: tuple[int, int]  # (height, width)
    silhouette_area_px: int
    parts: list[CadPart]
    silhouette: np.ndarray  # shape (H, W), bool
    stencil_map: np.ndarray  # shape (H, W), int — stencil_value per pixel, 0=background


class ProjectedPart(BaseModel):
    """A CAD part projected into real-image space via the homography.

    All coordinates are in real-image pixel space.
    """

    model_config = {"arbitrary_types_allowed": True}

    stencil_value: int
    real_centroid: tuple[float, float]  # (cx, cy) in real pixels
    real_bbox: tuple[int, int, int, int]  # (x, y, w, h) in real pixels
    search_window_bbox: tuple[int, int, int, int]  # (x, y, w, h) clamped to image
    real_mask: np.ndarray | None = Field(default=None)  # bool (H, W), warped from CAD mask


class Signals(BaseModel):
    sibling: float | None = None
    cad: float | None = None
    shape: float | None = None
    detect: float | None = None


class PartResult(BaseModel):
    model_config = {"arbitrary_types_allowed": True}

    part: CadPart
    status: Literal["present", "missing", "uncertain", "not_verifiable"]
    score: float | None
    signals: Signals
    real_polygon: list[tuple[float, float]] | None
    reason: str
    best_candidate_mask: np.ndarray | None = Field(default=None, exclude=True)


class UnexpectedObject(BaseModel):
    polygon: list[tuple[float, float]]
    closest_type: str
    score: float


class AlignmentInfo(BaseModel):
    method: Literal["corners", "affine", "refined", "manual"]
    confidence: float
    homography: list[list[float]]  # 3x3


class RunSummary(BaseModel):
    total: int
    present: int
    missing: int
    uncertain: int
    not_verifiable: int
    overall: Literal["pass", "fail", "needs_review"]


class RunReport(BaseModel):
    model_config = {"arbitrary_types_allowed": True}

    case_id: str
    photo: str
    alignment: AlignmentInfo
    summary: RunSummary
    parts: list[PartResult]
    unexpected: list[UnexpectedObject]
    timings_ms: dict[str, float]
    device: str
    peak_vram_mb: float | None
