"""Debug script for Phase 3: run full alignment on all photos and save overlays.

For each real photo in both cases:
1. Load the case and build the CAD inventory.
2. Run AssemblyLocaliser.localise() to get the real silhouette.
3. Run LayoutAligner.fit() to get the homography.
4. Optionally refine with LightGlue (if config.align.use_refinement is True).
5. Warp the CAD silhouette into real space and save a blue overlay PNG.

Outputs:
  outputs/case_01/debug/align_<photo_stem>.png
  outputs/case_02/debug/align_<photo_stem>.png
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure src/ is on the path when run directly.
_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT / "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from cadsight.align.layout import fit_layout  # noqa: E402
from cadsight.align.refine import refine_with_lightglue  # noqa: E402
from cadsight.cad.inventory import build_inventory  # noqa: E402
from cadsight.cad.mask_decoder import decode_mask  # noqa: E402
from cadsight.config import load_config  # noqa: E402
from cadsight.errors import AlignmentError  # noqa: E402
from cadsight.io.loader import load_case  # noqa: E402
from cadsight.real.assembly import AssemblyLocaliser  # noqa: E402
from cadsight.utils.logging import get_logger  # noqa: E402

logger = get_logger("scripts.debug_alignment")


def _make_overlay(real_rgb: np.ndarray, warped_sil: np.ndarray) -> np.ndarray:
    """Composite warped CAD silhouette as a blue semi-transparent overlay.

    Args:
        real_rgb: (H, W, 3) uint8 RGB photo.
        warped_sil: (H, W) bool mask of the warped CAD silhouette.

    Returns:
        (H, W, 3) uint8 RGB image with overlay.
    """
    overlay = real_rgb.copy()
    blue_layer = np.zeros_like(overlay)
    blue_layer[:, :, 2] = 255  # blue in RGB

    alpha = 0.35
    mask_bool = warped_sil.astype(bool)
    overlay[mask_bool] = (alpha * blue_layer[mask_bool] + (1 - alpha) * overlay[mask_bool]).astype(
        np.uint8
    )

    # Draw contour for clarity
    contours, _ = cv2.findContours(
        mask_bool.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    cv2.drawContours(overlay, contours, -1, (0, 100, 255), 2)
    return overlay


def _process_case(case_dir: Path, config) -> list[dict]:
    """Run alignment for all photos in one case.

    Args:
        case_dir: Path to the case directory.
        config: Loaded Config object.

    Returns:
        List of result dicts with keys: photo, method, confidence,
        lg_accepted (bool), error (str or None).
    """
    results = []
    localiser = AssemblyLocaliser()

    # Load inputs
    inputs = load_case(case_dir)

    # Load render
    render = cv2.imread(str(inputs.render_path), cv2.IMREAD_COLOR)
    if render is None:
        raise OSError(f"Cannot read render: {inputs.render_path}")
    render_rgb = cv2.cvtColor(render, cv2.COLOR_BGR2RGB)
    render_h, render_w = render.shape[:2]

    # Decode mask and build inventory
    decode_result = decode_mask(inputs.mask_path, inputs.parts, (render_h, render_w))
    stencil_map = decode_result.stencil_map

    inventory = build_inventory(stencil_map, inputs.parts, render_rgb, inputs.case_id)
    cad_sil = inventory.silhouette

    output_debug_dir = _REPO_ROOT / "outputs" / inputs.case_id / "debug"
    output_debug_dir.mkdir(parents=True, exist_ok=True)

    for photo_path in inputs.photo_paths:
        result: dict = {
            "photo": str(photo_path),
            "method": None,
            "confidence": None,
            "lg_accepted": False,
            "error": None,
        }

        try:
            real_bgr = cv2.imread(str(photo_path), cv2.IMREAD_COLOR)
            if real_bgr is None:
                raise AlignmentError(f"Cannot read photo: {photo_path}")
            real_rgb = cv2.cvtColor(real_bgr, cv2.COLOR_BGR2RGB)

            # Stage 4: Localise assembly
            real_sil, _ = localiser.localise(real_rgb, cad_sil, config)

            # Stage 5: Fit homography
            H, method, conf = fit_layout(cad_sil, real_sil, config)
            result["method"] = method
            result["confidence"] = conf
            lg_accepted = False

            # Optional LightGlue refinement
            if config.align.use_refinement:
                cad_render_resized = cv2.resize(
                    render_rgb,
                    (real_rgb.shape[1], real_rgb.shape[0]),
                    interpolation=cv2.INTER_LINEAR,
                )
                H_ref, conf_ref = refine_with_lightglue(
                    H, cad_render_resized, real_rgb, cad_sil, real_sil, config
                )
                if conf_ref > conf:
                    H, conf, method, lg_accepted = H_ref, conf_ref, "refined", True
                    result["method"] = method
                    result["confidence"] = conf
                    result["lg_accepted"] = lg_accepted

            # Warp CAD silhouette into real space
            h_real, w_real = real_rgb.shape[:2]
            warped = cv2.warpPerspective(
                cad_sil.astype(np.uint8),
                H,
                (w_real, h_real),
                flags=cv2.INTER_NEAREST,
            ).astype(bool)

            # Composite and save
            overlay = _make_overlay(real_rgb, warped)
            out_path = output_debug_dir / f"align_{photo_path.stem}.png"
            cv2.imwrite(str(out_path), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
            logger.info("Saved overlay: %s", out_path)

        except AlignmentError as exc:
            result["error"] = str(exc)
            logger.warning("Alignment failed for %s: %s", photo_path.name, exc)
        except Exception as exc:
            result["error"] = f"Unexpected error: {exc}"
            logger.error("Error for %s: %s", photo_path.name, exc, exc_info=True)

        results.append(result)

    return results


def main() -> None:
    """Run alignment debug on all case photos and print results."""
    config = load_config()

    cases = [
        _REPO_ROOT / "data" / "cases" / "case_01",
        _REPO_ROOT / "data" / "cases" / "case_02",
    ]

    all_results = []
    for case_dir in cases:
        if not case_dir.exists():
            logger.warning("Case directory not found: %s", case_dir)
            continue
        logger.info("Processing case: %s", case_dir.name)
        results = _process_case(case_dir, config)
        all_results.extend(results)

    print("\n" + "=" * 70)
    print("ALIGNMENT RESULTS")
    print("=" * 70)
    low_conf = []
    for r in all_results:
        photo_name = Path(r["photo"]).name
        if r["error"]:
            print(f"  FAILED  {photo_name}")
            print(f"          Error: {r['error']}")
        else:
            conf_str = f"{r['confidence']:.4f}" if r["confidence"] is not None else "N/A"
            lg_str = " [LG accepted]" if r["lg_accepted"] else ""
            flag = " <-- LOW" if r["confidence"] is not None and r["confidence"] < 0.70 else ""
            print(f"  {conf_str}  {r['method']:>8}  {photo_name}{lg_str}{flag}")
            if r["confidence"] is not None and r["confidence"] < 0.70:
                low_conf.append(r)

    print("=" * 70)
    if low_conf:
        print(f"\nWARNING: {len(low_conf)} photo(s) below 0.70 confidence threshold.")
        for r in low_conf:
            print(f"  {Path(r['photo']).name}: {r['confidence']:.4f}")
    else:
        print("\nAll photos >= 0.70 confidence.")


if __name__ == "__main__":
    main()
