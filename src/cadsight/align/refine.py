"""LightGlue-based homography refinement for layout alignment.

Optionally refines an initial homography using SuperPoint + LightGlue feature
matching. On any failure (too few matches, RANSAC failure, IoU regression),
the original homography is returned unchanged. Never raises.
"""

from __future__ import annotations

import logging

import cv2
import numpy as np

from cadsight.align.layout import warped_iou
from cadsight.config import Config

logger = logging.getLogger("cadsight.align.refine")


def refine_with_lightglue(
    H_init: np.ndarray,
    cad_image: np.ndarray,
    real_image: np.ndarray,
    cad_silhouette: np.ndarray,
    real_silhouette: np.ndarray,
    config: Config,
) -> tuple[np.ndarray, float]:
    """Attempt to refine an initial homography using SuperPoint + LightGlue.

    Runs feature matching restricted to the silhouette regions, fits a new
    homography with RANSAC, and returns the new one only if it improves the
    warped-silhouette IoU over the initial homography.

    On any failure (too few matches, RANSAC failure, no IoU improvement),
    the function logs a warning and returns (H_init, initial_confidence).
    It never raises an exception.

    Args:
        H_init: (3, 3) float64 homography from layout.py.
        cad_image: (H, W, 3) uint8 RGB CAD render.
        real_image: (H, W, 3) uint8 RGB real photo.
        cad_silhouette: (H_cad, W_cad) bool silhouette mask.
        real_silhouette: (H_real, W_real) bool silhouette mask.
        config: Loaded Config object.

    Returns:
        Tuple of (best_H, best_confidence) as (float64 ndarray, float).
        best_H is either H_init (if refinement fails or does not improve) or
        the new LightGlue-derived homography.
    """
    initial_confidence = warped_iou(cad_silhouette, H_init, real_silhouette)
    min_inliers = config.align.min_inliers

    try:
        return _run_lightglue(
            H_init,
            cad_image,
            real_image,
            cad_silhouette,
            real_silhouette,
            initial_confidence,
            min_inliers,
        )
    except Exception as exc:
        logger.warning("LightGlue refinement failed (%s); keeping initial homography.", exc)
        return (H_init, initial_confidence)


def _run_lightglue(
    H_init: np.ndarray,
    cad_image: np.ndarray,
    real_image: np.ndarray,
    cad_silhouette: np.ndarray,
    real_silhouette: np.ndarray,
    initial_confidence: float,
    min_inliers: int,
) -> tuple[np.ndarray, float]:
    """Internal LightGlue matching and homography fitting.

    Args:
        H_init: Initial (3, 3) float64 homography.
        cad_image: (H, W, 3) uint8 RGB CAD render.
        real_image: (H, W, 3) uint8 RGB real photo.
        cad_silhouette: (H_cad, W_cad) bool mask.
        real_silhouette: (H_real, W_real) bool mask.
        initial_confidence: Warped-IoU for H_init.
        min_inliers: Minimum RANSAC inlier count to accept new homography.

    Returns:
        (best_H, best_confidence).
    """
    from cadsight.models.registry import get_registry

    # Grayscale conversion
    cad_gray = cv2.cvtColor(cad_image, cv2.COLOR_RGB2GRAY)
    real_gray = cv2.cvtColor(real_image, cv2.COLOR_RGB2GRAY)

    matcher = get_registry().get("matcher")
    result = matcher.match(cad_gray, real_gray, mask0=cad_silhouette, mask1=real_silhouette)

    matches = result["matches"]  # (K, 2) int
    kp0 = result["keypoints0"]  # (N, 2) float
    kp1 = result["keypoints1"]  # (M, 2) float

    if len(matches) < min_inliers:
        logger.warning(
            "LightGlue: only %d matches (need %d); keeping initial homography.",
            len(matches),
            min_inliers,
        )
        return (H_init, initial_confidence)

    src_pts = kp0[matches[:, 0]].astype(np.float32)
    dst_pts = kp1[matches[:, 1]].astype(np.float32)

    H_new, inlier_mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)

    if H_new is None:
        logger.warning("LightGlue: RANSAC returned None; keeping initial homography.")
        return (H_init, initial_confidence)

    n_inliers = int(inlier_mask.sum()) if inlier_mask is not None else 0
    if n_inliers < min_inliers:
        logger.warning(
            "LightGlue: only %d RANSAC inliers (need %d); keeping initial homography.",
            n_inliers,
            min_inliers,
        )
        return (H_init, initial_confidence)

    new_confidence = warped_iou(cad_silhouette, H_new, real_silhouette)

    if new_confidence > initial_confidence:
        logger.info(
            "LightGlue refinement accepted: %.3f -> %.3f (inliers=%d).",
            initial_confidence,
            new_confidence,
            n_inliers,
        )
        return (H_new.astype(np.float64), new_confidence)

    logger.info(
        "LightGlue refinement not accepted (%.3f <= %.3f); keeping initial homography.",
        new_confidence,
        initial_confidence,
    )
    return (H_init, initial_confidence)
