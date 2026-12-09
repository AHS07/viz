"""Layout aligner: compute a homography from CAD silhouette to real silhouette.

Pure geometry (numpy, cv2, scipy). No torch or model imports.

Public entry point: fit_layout(cad_silhouette, real_silhouette, config).
"""

from __future__ import annotations

import logging

import cv2
import numpy as np

from cadsight.config import Config
from cadsight.errors import AlignmentError

logger = logging.getLogger("cadsight.align.layout")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def order_corners(pts: np.ndarray) -> np.ndarray:
    """Order 4 corner points as top-left, top-right, bottom-right, bottom-left.

    Splits points into top half (y < centroid y) and bottom half, then sorts
    each group left-to-right by x coordinate.

    Args:
        pts: Array of shape (4, 2) with (x, y) columns.

    Returns:
        Array of shape (4, 2) ordered [TL, TR, BR, BL].
    """
    pts = pts.astype(np.float64)
    cy = pts[:, 1].mean()

    top = pts[pts[:, 1] < cy]
    bottom = pts[pts[:, 1] >= cy]

    # If the split is uneven (all 4 on same side due to floating-point tie),
    # fall back to angle-based sort and re-split.
    if len(top) != 2 or len(bottom) != 2:
        cx = pts[:, 0].mean()
        angles = np.arctan2(pts[:, 1] - cy, pts[:, 0] - cx)
        idx = np.argsort(angles)
        pts_sorted = pts[idx]
        # After angle sort: right, bottom-right, bottom-left, left approx.
        # Reorder to TL, TR, BR, BL by splitting y again with a wider threshold.
        cy = pts_sorted[:, 1].mean()
        top = pts_sorted[pts_sorted[:, 1] < cy]
        bottom = pts_sorted[pts_sorted[:, 1] >= cy]
        if len(top) == 0:
            top = pts_sorted[:2]
            bottom = pts_sorted[2:]
        elif len(bottom) == 0:
            bottom = pts_sorted[2:]
            top = pts_sorted[:2]

    top = top[np.argsort(top[:, 0])]  # left, right
    bottom = bottom[np.argsort(bottom[:, 0])]  # left, right

    return np.array([top[0], top[1], bottom[1], bottom[0]], dtype=np.float64)


def _largest_contour(silhouette: np.ndarray) -> np.ndarray | None:
    """Return the largest contour of a binary silhouette mask.

    Args:
        silhouette: Boolean (H, W) array.

    Returns:
        Contour array of shape (N, 1, 2) or None if no contours found.
    """
    uint_mask = silhouette.astype(np.uint8) * 255
    contours, _ = cv2.findContours(uint_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    return max(contours, key=cv2.contourArea)


def _polygon_iou(pts: np.ndarray, silhouette: np.ndarray) -> float:
    """Compute IoU between a filled polygon and a silhouette mask.

    Args:
        pts: Array of shape (4, 2) corner points (x, y).
        silhouette: Boolean (H, W) mask.

    Returns:
        IoU as a float in [0, 1].
    """
    h, w = silhouette.shape
    poly_mask = np.zeros((h, w), dtype=np.uint8)
    pts_int = pts.astype(np.int32).reshape((-1, 1, 2))
    cv2.fillPoly(poly_mask, [pts_int], color=1)
    poly_bool = poly_mask.astype(bool)
    sil_bool = silhouette.astype(bool)
    intersection = int(np.logical_and(poly_bool, sil_bool).sum())
    union = int(np.logical_or(poly_bool, sil_bool).sum())
    if union == 0:
        return 0.0
    return intersection / union


def warped_iou(cad_sil: np.ndarray, H: np.ndarray, real_sil: np.ndarray) -> float:
    """Warp cad_sil into real space and compute pixel IoU with real_sil.

    Args:
        cad_sil: Boolean (H_cad, W_cad) silhouette mask.
        H: (3, 3) homography matrix mapping CAD space to real space.
        real_sil: Boolean (H_real, W_real) silhouette mask.

    Returns:
        IoU as a float in [0, 1].
    """
    h_real, w_real = real_sil.shape
    warped = cv2.warpPerspective(
        cad_sil.astype(np.uint8),
        H,
        (w_real, h_real),
        flags=cv2.INTER_NEAREST,
    ).astype(bool)
    sil_bool = real_sil.astype(bool)
    intersection = int(np.logical_and(warped, sil_bool).sum())
    union = int(np.logical_or(warped, sil_bool).sum())
    if union == 0:
        return 0.0
    return intersection / union


def _try_corner_extraction(
    contour: np.ndarray,
    silhouette: np.ndarray,
    min_corner_iou: float,
) -> np.ndarray | None:
    """Try to extract a good 4-corner approximation from a contour.

    Tries cv2.approxPolyDP at multiple epsilon factors and scores each
    4-point result by polygon-to-silhouette IoU. Returns the best-scoring
    corners if above min_corner_iou.

    Args:
        contour: Contour of shape (N, 1, 2).
        silhouette: Boolean (H, W) silhouette mask.
        min_corner_iou: Minimum IoU to accept the result.

    Returns:
        Ordered (4, 2) float64 corner array, or None if none qualify.
    """
    perimeter = cv2.arcLength(contour, closed=True)
    best_iou = -1.0
    best_pts: np.ndarray | None = None

    for factor in [0.01, 0.02, 0.03, 0.04, 0.05]:
        epsilon = factor * perimeter
        approx = cv2.approxPolyDP(contour, epsilon, closed=True)
        if len(approx) != 4:
            continue
        pts = approx.reshape(4, 2).astype(np.float64)
        # Score by IoU of convex hull of 4 points vs silhouette
        hull = cv2.convexHull(pts.astype(np.int32))
        hull_pts = hull.reshape(-1, 2).astype(np.float64)
        # Pad hull_pts to 4 points if convex hull of 4 coplanar points collapses
        if len(hull_pts) < 3:
            continue
        score = _polygon_iou(pts, silhouette)
        if score > best_iou:
            best_iou = score
            best_pts = pts

    if best_iou >= min_corner_iou and best_pts is not None:
        return order_corners(best_pts)
    return None


def _affine_to_homography(affine_3x2: np.ndarray) -> np.ndarray:
    """Convert a 2x3 affine matrix to a 3x3 homography.

    Args:
        affine_3x2: (2, 3) affine transform matrix.

    Returns:
        (3, 3) float64 homography with bottom row [0, 0, 1].
    """
    H = np.eye(3, dtype=np.float64)
    H[:2, :] = affine_3x2.astype(np.float64)
    return H


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------


class LayoutAligner:
    """Compute a homography from CAD silhouette to real silhouette.

    Uses a scored corner cascade (Step A) with an affine+rotation-scoring
    fallback (Step B). Raises AlignmentError if the best confidence remains
    below config.align.min_alignment_conf.
    """

    def fit(
        self,
        cad_silhouette: np.ndarray,
        real_silhouette: np.ndarray,
        config: Config,
    ) -> tuple[np.ndarray, str, float]:
        """Fit a homography from CAD space to real space.

        Args:
            cad_silhouette: Boolean (H_cad, W_cad) silhouette mask.
            real_silhouette: Boolean (H_real, W_real) silhouette mask.
            config: Loaded Config object.

        Returns:
            Tuple of (H, method, confidence) where H is (3, 3) float64,
            method is one of 'corners' or 'affine', and confidence is IoU.

        Raises:
            AlignmentError: If no contour is found in either silhouette, or if
                confidence < config.align.min_alignment_conf after all steps.
        """
        min_corner_iou = config.align.min_corner_iou
        min_conf = config.align.min_alignment_conf

        cad_contour = _largest_contour(cad_silhouette)
        real_contour = _largest_contour(real_silhouette)

        if cad_contour is None:
            raise AlignmentError("No contour found in CAD silhouette.")
        if real_contour is None:
            raise AlignmentError("No contour found in real silhouette.")

        # --- Step A: scored corner cascade -----------------------------------
        cad_corners = _try_corner_extraction(cad_contour, cad_silhouette, min_corner_iou)
        real_corners = _try_corner_extraction(real_contour, real_silhouette, min_corner_iou)

        if cad_corners is not None and real_corners is not None:
            H, mask = cv2.findHomography(cad_corners, real_corners, cv2.RANSAC)
            if H is not None:
                conf = warped_iou(cad_silhouette, H, real_silhouette)
                logger.info("Corner homography confidence: %.3f", conf)
                if conf >= min_conf:
                    return (H.astype(np.float64), "corners", conf)
                logger.warning(
                    "Corner homography confidence %.3f below threshold %.3f; trying affine.",
                    conf,
                    min_conf,
                )
            else:
                logger.warning("cv2.findHomography returned None for corners; trying affine.")
        else:
            logger.info(
                "Corner extraction did not meet min_corner_iou=%.2f; using affine fallback.",
                min_corner_iou,
            )

        # --- Step B: affine with 4-rotation scoring --------------------------
        H_affine, conf_affine = self._affine_fallback(
            cad_contour, real_contour, cad_silhouette, real_silhouette
        )

        logger.info("Affine fallback confidence: %.3f", conf_affine)

        if conf_affine < min_conf:
            raise AlignmentError(
                f"Alignment confidence {conf_affine:.2f} below threshold {min_conf:.2f}. "
                "Use --manual-box or draw a box in the UI."
            )

        return (H_affine, "affine", conf_affine)

    def _affine_fallback(
        self,
        cad_contour: np.ndarray,
        real_contour: np.ndarray,
        cad_silhouette: np.ndarray,
        real_silhouette: np.ndarray,
    ) -> tuple[np.ndarray, float]:
        """Fit affine transform via minAreaRect with 4-rotation scoring.

        Args:
            cad_contour: Largest CAD contour (N, 1, 2).
            real_contour: Largest real contour (N, 1, 2).
            cad_silhouette: Boolean (H, W) CAD mask.
            real_silhouette: Boolean (H, W) real mask.

        Returns:
            Tuple of (H_3x3 float64, confidence float).
        """
        cad_rect = cv2.minAreaRect(cad_contour)
        real_rect = cv2.minAreaRect(real_contour)

        cad_box = cv2.boxPoints(cad_rect).astype(np.float64)  # (4, 2)
        real_box = cv2.boxPoints(real_rect).astype(np.float64)  # (4, 2)

        cad_ordered = order_corners(cad_box)
        real_ordered = order_corners(real_box)

        best_H: np.ndarray = np.eye(3, dtype=np.float64)
        best_iou = -1.0

        for rotation in range(4):
            rotated_cad = np.roll(cad_ordered, rotation, axis=0)
            # Use first 3 points for affine (3-point fit is exact)
            src = rotated_cad[:3].astype(np.float32)
            dst = real_ordered[:3].astype(np.float32)
            affine = cv2.getAffineTransform(src, dst)  # (2, 3)
            H_candidate = _affine_to_homography(affine)
            iou = warped_iou(cad_silhouette, H_candidate, real_silhouette)
            if iou > best_iou:
                best_iou = iou
                best_H = H_candidate

        return best_H, best_iou


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def fit_layout(
    cad_silhouette: np.ndarray,
    real_silhouette: np.ndarray,
    config: Config,
) -> tuple[np.ndarray, str, float]:
    """Fit a homography from CAD space to real space.

    Public entry point that delegates to LayoutAligner.fit().

    Args:
        cad_silhouette: Boolean (H_cad, W_cad) silhouette mask.
        real_silhouette: Boolean (H_real, W_real) silhouette mask.
        config: Loaded Config object.

    Returns:
        Tuple of (H, method, confidence) where H is (3, 3) float64,
        method is 'corners' or 'affine', and confidence is IoU in [0, 1].

    Raises:
        AlignmentError: If confidence < config.align.min_alignment_conf.
    """
    return LayoutAligner().fit(cad_silhouette, real_silhouette, config)
