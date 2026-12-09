"""GPU integration tests for the full alignment pipeline (Phase 3).

Requires CUDA and real model weights. All tests are marked @pytest.mark.gpu
and skipped when CUDA is unavailable.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import pytest

pytest.importorskip("torch")

import torch  # noqa: E402

pytestmark = pytest.mark.gpu

if not torch.cuda.is_available():
    pytest.skip("CUDA not available", allow_module_level=True)

_DATA_ROOT = Path(__file__).resolve().parent.parent / "data" / "cases"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _run_alignment(case_id: str, photo_path: Path) -> dict:
    """Run the full localise + align pipeline on one photo.

    Args:
        case_id: Case identifier string.
        photo_path: Path to the real photo.

    Returns:
        Dict with keys: confidence, method, lg_accepted.
    """
    from cadsight.align.layout import fit_layout
    from cadsight.align.refine import refine_with_lightglue
    from cadsight.cad.inventory import build_inventory
    from cadsight.cad.mask_decoder import decode_mask
    from cadsight.config import load_config
    from cadsight.io.loader import load_case
    from cadsight.real.assembly import AssemblyLocaliser

    config = load_config()
    case_dir = _DATA_ROOT / case_id
    inputs = load_case(case_dir)

    render_bgr = cv2.imread(str(inputs.render_path), cv2.IMREAD_COLOR)
    render_rgb = cv2.cvtColor(render_bgr, cv2.COLOR_BGR2RGB)
    render_h, render_w = render_bgr.shape[:2]

    decode_result = decode_mask(inputs.mask_path, inputs.parts, (render_h, render_w))
    stencil_map = decode_result.stencil_map
    inventory = build_inventory(stencil_map, inputs.parts, render_rgb, case_id)
    cad_sil = inventory.silhouette

    real_bgr = cv2.imread(str(photo_path), cv2.IMREAD_COLOR)
    real_rgb = cv2.cvtColor(real_bgr, cv2.COLOR_BGR2RGB)

    localiser = AssemblyLocaliser()
    real_sil, _ = localiser.localise(real_rgb, cad_sil, config)

    H, method, conf = fit_layout(cad_sil, real_sil, config)
    lg_accepted = False

    if config.align.use_refinement:
        h_r, w_r = real_rgb.shape[:2]
        cad_resized = cv2.resize(render_rgb, (w_r, h_r), interpolation=cv2.INTER_LINEAR)
        H_ref, conf_ref = refine_with_lightglue(H, cad_resized, real_rgb, cad_sil, real_sil, config)
        if conf_ref > conf:
            H, conf, method, lg_accepted = H_ref, conf_ref, "refined", True

    return {"confidence": conf, "method": method, "lg_accepted": lg_accepted}


def _get_photo_paths(case_id: str) -> list[Path]:
    """Return sorted photo paths for a case."""
    from cadsight.io.loader import load_case

    case_dir = _DATA_ROOT / case_id
    inputs = load_case(case_dir)
    return inputs.photo_paths


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.gpu
def test_full_alignment_case01_photo01() -> None:
    """Full localise + align on case_01 first photo: confidence >= 0.70."""
    photos = _get_photo_paths("case_01")
    assert photos, "No photos found for case_01"
    result = _run_alignment("case_01", photos[0])
    conf = result["confidence"]
    assert conf >= 0.70, (
        f"Alignment confidence {conf:.4f} < 0.70 for {photos[0].name} (method={result['method']})"
    )


@pytest.mark.gpu
def test_full_alignment_all_photos() -> None:
    """Full localise + align on all 5 photos: all confidences >= 0.70."""
    failures: list[str] = []

    for case_id in ("case_01", "case_02"):
        photos = _get_photo_paths(case_id)
        for photo_path in photos:
            result = _run_alignment(case_id, photo_path)
            conf = result["confidence"]
            if conf < 0.70:
                failures.append(
                    f"{case_id}/{photo_path.name}: conf={conf:.4f} method={result['method']}"
                )

    assert not failures, f"{len(failures)} photo(s) below 0.70 confidence:\n" + "\n".join(failures)
