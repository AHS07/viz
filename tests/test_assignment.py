"""Unit tests for verify/assignment.py.

All tests are CPU-only (no GPU required). Synthetic masks and PartResult objects
are built without loading any model weights.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from cadsight.schemas import CadPart, PartResult, ProjectedPart, Signals
from cadsight.verify.assignment import assign

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_config(use_amg: bool = True):
    """Return a Config loaded from the default YAML, with use_amg overridden."""
    from cadsight.config import load_config

    cfg = load_config()
    # Override use_amg by constructing a new AmgConfig
    from cadsight.config import AmgConfig

    new_amg = AmgConfig(use_amg=use_amg, points_per_side=cfg.amg.points_per_side)
    return cfg.model_copy(update={"amg": new_amg})


def _make_cad_part(stencil_value: int) -> CadPart:
    return CadPart(
        stencil_value=stencil_value,
        name=f"part_{stencil_value}",
        display_type=f"part_{stencil_value}",
        instance_index=None,
        visibility="visible",
        area_px=400,
        bbox=(0, 0, 20, 20),
        centroid=(10.0, 10.0),
        contour=[],
        support_stencil=None,
        role="small",
        part_type_id=0,
        reference_crop=np.zeros((224, 224, 3), dtype=np.uint8),
    )


def _make_projected(stencil_value: int, cx: float, cy: float, size: int = 20) -> ProjectedPart:
    mask = np.zeros((100, 100), dtype=bool)
    mask[int(cy) : int(cy) + size, int(cx) : int(cx) + size] = True
    return ProjectedPart(
        stencil_value=stencil_value,
        real_centroid=(cx + size / 2, cy + size / 2),
        real_bbox=(int(cx), int(cy), size, size),
        search_window_bbox=(int(cx), int(cy), size, size),
        real_mask=mask,
    )


def _make_candidate_mask(cx: float, cy: float, size: int = 20) -> np.ndarray:
    mask = np.zeros((100, 100), dtype=bool)
    mask[int(cy) : int(cy) + size, int(cx) : int(cx) + size] = True
    return mask


def _make_part_result(
    stencil_value: int,
    status: str,
    candidate_mask: np.ndarray | None,
) -> PartResult:
    return PartResult(
        part=_make_cad_part(stencil_value),
        status=status,
        score=0.75,
        signals=Signals(shape=0.75),
        real_polygon=None,
        reason="Present: test",
        best_candidate_mask=candidate_mask,
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_cost_matrix_and_assignment():
    """Two present parts each get their closest candidate mask assigned."""
    config = _make_config(use_amg=True)

    # Part 1 projected to top-left; candidate mask also top-left -> low cost
    # Part 2 projected to bottom-right; candidate mask also bottom-right -> low cost
    proj_1 = _make_projected(1, cx=5.0, cy=5.0, size=20)
    proj_2 = _make_projected(2, cx=65.0, cy=65.0, size=20)

    cand_1 = _make_candidate_mask(cx=5.0, cy=5.0, size=20)  # close to part 1
    cand_2 = _make_candidate_mask(cx=65.0, cy=65.0, size=20)  # close to part 2

    results = [
        _make_part_result(1, "present", cand_1),
        _make_part_result(2, "present", cand_2),
    ]
    projected = {1: proj_1, 2: proj_2}

    updated = assign(results, projected, config)

    # Both parts should remain 'present' (each uniquely assigned its own mask)
    statuses = {r.part.stencil_value: r.status for r in updated}
    assert statuses[1] == "present"
    assert statuses[2] == "present"


def test_one_to_one_constraint_duplicate_mask():
    """When both present parts share the same mask, only one stays present."""
    config = _make_config(use_amg=True)

    # Both parts projected to different locations
    proj_1 = _make_projected(1, cx=5.0, cy=5.0, size=20)
    proj_2 = _make_projected(2, cx=65.0, cy=65.0, size=20)

    # Both reference the SAME candidate mask object
    shared_mask = _make_candidate_mask(cx=5.0, cy=5.0, size=20)

    results = [
        _make_part_result(1, "present", shared_mask),
        _make_part_result(2, "present", shared_mask),
    ]
    projected = {1: proj_1, 2: proj_2}

    updated = assign(results, projected, config)

    statuses = {r.part.stencil_value: r.status for r in updated}

    # Exactly one must be present and one must be uncertain
    present_count = sum(1 for s in statuses.values() if s == "present")
    uncertain_count = sum(1 for s in statuses.values() if s == "uncertain")
    assert present_count == 1, f"Expected 1 present, got {present_count}: {statuses}"
    assert uncertain_count == 1, f"Expected 1 uncertain, got {uncertain_count}: {statuses}"


def test_no_naming_import():
    """verify/assignment.py must not import from cadsight.cad.naming."""
    assignment_path = Path(__file__).parent.parent / "src" / "cadsight" / "verify" / "assignment.py"
    source = assignment_path.read_text(encoding="utf-8")
    forbidden = [
        "from cadsight.cad.naming",
        "from cadsight.cad import naming",
        "import cadsight.cad.naming",
        "from .naming",
    ]
    for pattern in forbidden:
        assert pattern not in source, f"assignment.py contains forbidden import: '{pattern}'"
