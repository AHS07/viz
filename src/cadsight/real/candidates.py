"""Project CAD parts into real-image space and generate segmentation candidates.

Provides project_parts() to warp each visible CadPart mask through the alignment
homography, and SAM2CandidateSource to fetch multi-mask SAM 2 candidates per part.
No part names are used anywhere in this module.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Protocol

import cv2
import numpy as np

from cadsight.config import Config
from cadsight.schemas import CadInventory, ProjectedPart
from cadsight.utils.logging import get_logger

if TYPE_CHECKING:
    from cadsight.models.sam2_model import Sam2Model

logger = get_logger("real.candidates")


def project_parts(
    inventory: CadInventory,
    H: np.ndarray,
    real_shape: tuple[int, int],
    alignment_confidence: float,
    config: Config,
) -> dict[int, ProjectedPart]:
    """Warp each visible CAD part mask into real-image space.

    For each visible CadPart, the binary CAD mask is warped via H into real_shape,
    centroid and bounding box are computed, and a search window is derived from the
    projected area scaled by alignment_confidence.

    Args:
        inventory: CadInventory with visible and not_verifiable parts.
        H: 3x3 float64 homography mapping CAD pixels to real pixels.
        real_shape: (height, width) of the real image.
        alignment_confidence: Alignment IoU in [0, 1]; lower -> wider search window.
        config: Loaded Config with candidates.search_window_scale.

    Returns:
        Dict mapping stencil_value -> ProjectedPart for each visible part that
        projects at least one pixel into the real image.
    """
    real_h, real_w = real_shape
    cad_h, cad_w = inventory.render_shape
    result: dict[int, ProjectedPart] = {}

    conf = max(alignment_confidence, 0.01)  # avoid division by zero

    for part in inventory.parts:
        if part.visibility != "visible":
            continue

        # Build CAD binary mask
        cad_mask = np.zeros((cad_h, cad_w), dtype=np.uint8)
        bbox_x, bbox_y, bbox_w, bbox_h = part.bbox
        x2 = min(cad_w, bbox_x + bbox_w)
        y2 = min(cad_h, bbox_y + bbox_h)
        cad_mask[bbox_y:y2, bbox_x:x2] = 1

        # Build exact pixel mask from contour if available
        if part.contour:
            pts = np.array(part.contour, dtype=np.int32).reshape((-1, 1, 2))
            exact_mask = np.zeros((cad_h, cad_w), dtype=np.uint8)
            cv2.fillPoly(exact_mask, [pts], color=1)
            cad_mask = exact_mask

        # Warp into real space
        warped = cv2.warpPerspective(
            cad_mask,
            H,
            (real_w, real_h),
            flags=cv2.INTER_NEAREST,
        ).astype(bool)

        projected_area = int(warped.sum())
        if projected_area == 0:
            logger.debug("Part stencil=%d projects to 0 pixels; skipping.", part.stencil_value)
            continue

        # Centroid of warped mask
        ys, xs = np.where(warped)
        cx = float(xs.mean())
        cy = float(ys.mean())

        # Bounding rect of warped mask
        x_bnd, y_bnd, w_bnd, h_bnd = cv2.boundingRect(warped.astype(np.uint8))

        # Search window
        sw = int(config.candidates.search_window_scale * math.sqrt(projected_area) / conf)
        sw = max(sw, 4)

        half = sw // 2
        sw_x = max(0, int(cx) - half)
        sw_y = max(0, int(cy) - half)
        sw_x2 = min(real_w, sw_x + sw)
        sw_y2 = min(real_h, sw_y + sw)
        # Clamp width/height to what fits
        actual_sw_w = sw_x2 - sw_x
        actual_sw_h = sw_y2 - sw_y

        result[part.stencil_value] = ProjectedPart(
            stencil_value=part.stencil_value,
            real_centroid=(cx, cy),
            real_bbox=(x_bnd, y_bnd, w_bnd, h_bnd),
            search_window_bbox=(sw_x, sw_y, actual_sw_w, actual_sw_h),
            real_mask=warped,
        )

    return result


class CandidateSource(Protocol):
    """Protocol for objects that generate candidate segmentation masks."""

    def get_candidates(
        self,
        real_image: np.ndarray,
        projected_region: np.ndarray,
        centroid_real: tuple[float, float],
        search_window: tuple[int, int, int, int],
    ) -> list[np.ndarray]:
        """Return candidate boolean masks for a projected part region.

        Args:
            real_image: uint8 RGB real photo (H, W, 3).
            projected_region: bool (H, W) warped CAD mask in real space.
            centroid_real: (cx, cy) of the projected centroid in real pixels.
            search_window: (x, y, w, h) search window clamped to image bounds.

        Returns:
            List of boolean (H, W) masks. May be empty on failure.
        """
        ...


class SAM2CandidateSource:
    """CandidateSource that uses SAM 2 point prompts to generate 3 candidate masks.

    The SAM 2 model is obtained from the registry at call time, never held as an
    attribute, so the caller controls model lifecycle and VRAM.
    """

    def get_all_candidates_batched(
        self,
        real_image: np.ndarray,
        centroids: dict[int, tuple[float, float]],
    ) -> dict[int, list[np.ndarray]]:
        """Set SAM2 image encoder ONCE then run all point prompts.

        Encodes the image once, then iterates over all centroids without
        re-encoding. This is 10–13× faster than calling get_candidates per part.

        Args:
            real_image: uint8 RGB real photo (H, W, 3).
            centroids: Dict mapping stencil_value -> (cx, cy) centroid.

        Returns:
            Dict mapping stencil_value -> list of up to 3 boolean (H, W) masks.
        """
        import torch

        from cadsight.models.registry import get_registry

        sam: Sam2Model = get_registry().get("sam2")
        result: dict[int, list[np.ndarray]] = {}

        try:
            with torch.inference_mode():
                sam._predictor.set_image(real_image)
                for sv, (cx, cy) in centroids.items():
                    try:
                        coords = np.array([[cx, cy]], dtype=np.float32)
                        labels = np.array([1], dtype=np.int32)
                        masks, _scores, _logits = sam._predictor.predict(
                            point_coords=coords,
                            point_labels=labels,
                            multimask_output=True,
                        )
                        result[sv] = [m.astype(bool) for m in masks]
                    except Exception as exc:
                        logger.warning(
                            "SAM2 prediction failed for sv=%d centroid=(%s,%s): %s",
                            sv,
                            cx,
                            cy,
                            exc,
                        )
                        result[sv] = []
        except Exception as exc:
            logger.warning("SAM2 set_image failed: %s", exc)
            for sv in centroids:
                result[sv] = []

        return result

    def get_candidates(
        self,
        real_image: np.ndarray,
        projected_region: np.ndarray,
        centroid_real: tuple[float, float],
        search_window: tuple[int, int, int, int],
    ) -> list[np.ndarray]:
        """Run SAM 2 point-prompt at centroid_real and return all 3 masks.

        Args:
            real_image: uint8 RGB real photo (H, W, 3).
            projected_region: bool (H, W) warped CAD mask (unused here, available
                for future refinement).
            centroid_real: (cx, cy) prompt point in real pixels.
            search_window: (x, y, w, h) search window (unused here, available for
                future crop optimisation).

        Returns:
            List of up to 3 boolean (H, W) masks, or empty list on failure.
        """
        import torch

        from cadsight.models.registry import get_registry

        sam: Sam2Model = get_registry().get("sam2")
        try:
            with torch.inference_mode():
                sam._predictor.set_image(real_image)
                coords = np.array([centroid_real], dtype=np.float32)
                labels = np.array([1], dtype=np.int32)
                masks, _scores, _logits = sam._predictor.predict(
                    point_coords=coords,
                    point_labels=labels,
                    multimask_output=True,
                )
            return [m.astype(bool) for m in masks]
        except Exception as exc:
            logger.warning("SAM2 point prediction failed at centroid=%s: %s", centroid_real, exc)
            return []
