"""Unit tests for verify/siblings.py.

All tests are CPU-only (no GPU required). Synthetic numpy embeddings are used
so no model weights are needed.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from cadsight.schemas import CadPart
from cadsight.verify.siblings import compute_sibling_signal

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_part(stencil_value: int, part_type_id: int) -> CadPart:
    """Create a minimal visible CadPart for testing."""
    return CadPart(
        stencil_value=stencil_value,
        name=f"part_{stencil_value}",
        display_type=f"part_{stencil_value}",
        instance_index=None,
        visibility="visible",
        area_px=100,
        bbox=(0, 0, 10, 10),
        centroid=(5.0, 5.0),
        contour=[],
        support_stencil=None,
        role="small",
        part_type_id=part_type_id,
        reference_crop=np.zeros((224, 224, 3), dtype=np.uint8),
    )


def _make_config():
    """Return a Config loaded from the default YAML."""
    from cadsight.config import load_config

    return load_config()


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_two_present_two_absent_siblings():
    """4 siblings with clearly distinct embeddings: returns 0.85 / 0.15 correctly.

    Parts 1+2 have ROI embeddings near their CAD reference (present cluster).
    Parts 3+4 have ROI embeddings near a background embedding (absent cluster).
    """
    rng = np.random.default_rng(42)

    # CAD reference direction (unit vector in 1536-D)
    cad_direction = rng.standard_normal(1536).astype(np.float32)
    cad_direction /= np.linalg.norm(cad_direction)

    # Background direction (orthogonal-ish)
    bg_direction = rng.standard_normal(1536).astype(np.float32)
    bg_direction -= np.dot(bg_direction, cad_direction) * cad_direction
    bg_direction /= np.linalg.norm(bg_direction)

    noise_scale = 0.05

    # Present parts: ROI close to CAD direction
    roi_1 = cad_direction + rng.standard_normal(1536).astype(np.float32) * noise_scale
    roi_1 /= np.linalg.norm(roi_1)
    roi_2 = cad_direction + rng.standard_normal(1536).astype(np.float32) * noise_scale
    roi_2 /= np.linalg.norm(roi_2)

    # Absent parts: ROI close to BG direction
    roi_3 = bg_direction + rng.standard_normal(1536).astype(np.float32) * noise_scale
    roi_3 /= np.linalg.norm(roi_3)
    roi_4 = bg_direction + rng.standard_normal(1536).astype(np.float32) * noise_scale
    roi_4 /= np.linalg.norm(roi_4)

    parts = [_make_part(sv, part_type_id=0) for sv in [1, 2, 3, 4]]

    real_roi_embeddings = {1: roi_1, 2: roi_2, 3: roi_3, 4: roi_4}
    cad_embeddings = {sv: cad_direction.copy() for sv in [1, 2, 3, 4]}
    background_embeddings = {sv: bg_direction.copy() for sv in [1, 2, 3, 4]}
    detect_scores = dict.fromkeys([1, 2, 3, 4], 0.0)

    config = _make_config()

    score_1 = compute_sibling_signal(
        parts[0],
        parts,
        real_roi_embeddings,
        cad_embeddings,
        detect_scores,
        background_embeddings,
        config,
    )
    score_3 = compute_sibling_signal(
        parts[2],
        parts,
        real_roi_embeddings,
        cad_embeddings,
        detect_scores,
        background_embeddings,
        config,
    )

    assert score_1 is not None
    assert score_3 is not None
    # Present cluster should score 0.85, absent should score 0.15
    assert score_1 == 0.85, f"Part 1 (present) expected 0.85, got {score_1}"
    assert score_3 == 0.15, f"Part 3 (absent) expected 0.15, got {score_3}"


def test_fewer_than_two_siblings_returns_none():
    """When fewer than 2 other siblings exist, return None."""
    config = _make_config()

    # Only 1 sibling (stencil 2) in addition to target (stencil 1)
    parts = [_make_part(1, 0), _make_part(2, 0)]
    roi = {sv: np.ones(1536, dtype=np.float32) / np.sqrt(1536) for sv in [1, 2]}
    cad = roi.copy()
    bg = {sv: np.zeros(1536, dtype=np.float32) for sv in [1, 2]}
    det = dict.fromkeys([1, 2], 0.0)

    result = compute_sibling_signal(parts[0], parts, roi, cad, det, bg, config)
    assert result is None


def test_all_similar_embeddings_uses_fallback():
    """All siblings with similar embeddings: silhouette < 0.1 -> fallback, returns float in [0,1]."""
    rng = np.random.default_rng(7)
    config = _make_config()

    # All 4 parts have very similar ROI embeddings (no clear cluster split)
    base = rng.standard_normal(1536).astype(np.float32)
    base /= np.linalg.norm(base)

    parts = [_make_part(sv, part_type_id=1) for sv in [1, 2, 3, 4]]
    noise = 0.001

    roi = {sv: (base + rng.standard_normal(1536).astype(np.float32) * noise) for sv in [1, 2, 3, 4]}
    # Normalize
    roi = {sv: v / np.linalg.norm(v) for sv, v in roi.items()}

    cad = {sv: base.copy() for sv in [1, 2, 3, 4]}
    bg = {sv: -base.copy() for sv in [1, 2, 3, 4]}  # opposite direction
    det = dict.fromkeys([1, 2, 3, 4], 0.0)

    result = compute_sibling_signal(parts[0], parts, roi, cad, det, bg, config)
    assert result is not None, "Fallback should return a float, not None"
    assert 0.0 <= result <= 1.0, f"Fallback result out of [0,1]: {result}"


def test_no_naming_import():
    """verify/siblings.py must not import from cadsight.cad.naming."""
    siblings_path = Path(__file__).parent.parent / "src" / "cadsight" / "verify" / "siblings.py"
    source = siblings_path.read_text(encoding="utf-8")
    forbidden = [
        "from cadsight.cad.naming",
        "from cadsight.cad import naming",
        "import cadsight.cad.naming",
        "from .naming",
    ]
    for pattern in forbidden:
        assert pattern not in source, f"siblings.py contains forbidden import: '{pattern}'"
