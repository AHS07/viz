"""Assembly localiser: find the assembly in a real photo and produce a silhouette mask.

Uses OWLv2 to propose candidate bounding boxes, then SAM 2 to segment each box.
The best mask is chosen by a composite score of silhouette IoU, Hu moment
similarity, and image centrality. Falls back to a user-supplied box if needed.
"""

from __future__ import annotations

import logging

import cv2
import numpy as np

from cadsight.config import Config
from cadsight.errors import AlignmentError

logger = logging.getLogger("cadsight.real.assembly")

_MAX_CANDIDATES = 5


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def pixel_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    """Compute pixel-level intersection-over-union of two boolean masks.

    Both masks are cast to bool before comparison.

    Args:
        mask_a: Boolean (H, W) array.
        mask_b: Boolean (H, W) array.

    Returns:
        IoU as a float in [0, 1]. Returns 0.0 if the union is empty.
    """
    a = mask_a.astype(bool)
    b = mask_b.astype(bool)
    intersection = int(np.logical_and(a, b).sum())
    union = int(np.logical_or(a, b).sum())
    if union == 0:
        return 0.0
    return intersection / union


def hu_moment_distance(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    """Sum of absolute differences of the first 4 log-normalised Hu moments.

    Args:
        mask_a: Boolean (H, W) array.
        mask_b: Boolean (H, W) array.

    Returns:
        Non-negative float. Returns 1.0 if either mask is empty.
    """

    def _hu(mask: np.ndarray) -> np.ndarray:
        m = cv2.moments(mask.astype(np.uint8))
        hu = cv2.HuMoments(m).flatten()  # 7 moments
        # Log-normalise (standard Hu comparison formula)
        with np.errstate(divide="ignore", invalid="ignore"):
            log_hu = np.sign(hu) * np.log10(np.abs(hu) + 1e-10)
        return log_hu[:4]

    if not mask_a.any() or not mask_b.any():
        return 1.0

    hu_a = _hu(mask_a)
    hu_b = _hu(mask_b)
    # Normalise to [0, inf) by dividing by the max absolute value across both
    max_abs = np.maximum(np.abs(hu_a), np.abs(hu_b))
    max_abs = np.where(max_abs < 1e-10, 1.0, max_abs)
    return float(np.sum(np.abs(hu_a - hu_b) / max_abs))


def mask_centroid(mask: np.ndarray) -> tuple[float, float]:
    """Compute the centroid (cx, cy) of a boolean mask.

    Args:
        mask: Boolean (H, W) array.

    Returns:
        (cx, cy) as floats. Returns (0.0, 0.0) if the mask is empty.
    """
    ys, xs = np.where(mask.astype(bool))
    if len(xs) == 0:
        return (0.0, 0.0)
    return (float(xs.mean()), float(ys.mean()))


def _score_mask(
    mask: np.ndarray,
    cad_sil: np.ndarray,
) -> float:
    """Compute composite score for one candidate real mask.

    Resizes both masks to their tight bounding boxes before computing IoU and Hu
    moment similarity, combined with size-fraction agreement and image centrality.

    Args:
        mask: Boolean (H_real, W_real) array.
        cad_sil: Boolean (H_cad, W_cad) CAD silhouette mask.

    Returns:
        Score in [0, 1].
    """
    h, w = mask.shape
    mask_b = mask.astype(bool)
    cad_b = cad_sil.astype(bool)

    ys1, xs1 = np.where(mask_b)
    ys2, xs2 = np.where(cad_b)
    if len(xs1) == 0 or len(xs2) == 0:
        return 0.0

    # Resize both to tight bounding box (architecture Stage 4 Step 3)
    m_crop = cv2.resize(
        mask_b[ys1.min() : ys1.max() + 1, xs1.min() : xs1.max() + 1].astype(np.uint8),
        (128, 128),
        interpolation=cv2.INTER_NEAREST,
    ).astype(bool)
    c_crop = cv2.resize(
        cad_b[ys2.min() : ys2.max() + 1, xs2.min() : xs2.max() + 1].astype(np.uint8),
        (128, 128),
        interpolation=cv2.INTER_NEAREST,
    ).astype(bool)

    bb_iou = pixel_iou(m_crop, c_crop)
    hu_dist = hu_moment_distance(m_crop, c_crop)
    cx, cy = mask_centroid(mask_b)
    centrality = 1.0 - 2.0 * max(abs(cx / w - 0.5), abs(cy / h - 0.5))

    mask_frac = float(mask_b.sum()) / float(h * w)
    cad_h, cad_w = cad_b.shape
    cad_frac = float(cad_b.sum()) / float(cad_h * cad_w)
    size_ratio = (
        min(mask_frac, cad_frac) / max(mask_frac, cad_frac) if max(mask_frac, cad_frac) > 0 else 0.0
    )

    score = 0.40 * bb_iou + 0.25 * size_ratio + 0.20 * (1.0 - min(hu_dist, 1.0)) + 0.15 * centrality
    return float(score)


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------


class AssemblyLocaliser:
    """Locate the assembly in a real photo and produce a silhouette mask.

    Uses OWLv2 to propose candidate boxes, then SAM 2 to segment each. Scores
    each mask against the CAD silhouette and returns the best match. Raises
    AlignmentError if no good match is found.
    """

    def localise(
        self,
        real_image_rgb: np.ndarray,
        cad_silhouette: np.ndarray,
        config: Config,
    ) -> tuple[np.ndarray, tuple[float, float, float, float]]:
        """Find the assembly in the real photo.

        Args:
            real_image_rgb: (H, W, 3) uint8 RGB photo.
            cad_silhouette: (H_cad, W_cad) bool CAD silhouette mask.
            config: Loaded Config object.

        Returns:
            Tuple of (best_mask, best_box_xyxy) where best_mask is a boolean
            (H, W) array and best_box_xyxy is (x1, y1, x2, y2).

        Raises:
            AlignmentError: If OWLv2 finds no candidates or no mask meets the
                min_silhouette_score threshold.
        """
        from cadsight.models.registry import get_registry

        h_real, w_real = real_image_rgb.shape[:2]

        # --- OWLv2 candidate boxes -------------------------------------------
        owl = get_registry().get("owlv2")
        detections = owl.detect(
            real_image_rgb,
            config.localiser.prompts,
            score_threshold=0.05,
        )

        if not detections:
            raise AlignmentError("OWLv2 found no candidate boxes for assembly localisation.")

        # Sort by score descending and keep top _MAX_CANDIDATES
        detections_sorted = sorted(detections, key=lambda d: d["score"], reverse=True)
        candidates = detections_sorted[:_MAX_CANDIDATES]

        # If multiple large detections share the same label and overlap (e.g. OWLv2
        # splitting one box into left/right halves), include their union box.
        img_area = float(h_real * w_real)
        large_by_label: dict[str, list[tuple[float, float, float, float]]] = {}
        for det in detections_sorted:
            b = det["box_xyxy"]
            b_area = max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))
            if b_area >= 0.05 * img_area:
                large_by_label.setdefault(det.get("label", ""), []).append(
                    (float(b[0]), float(b[1]), float(b[2]), float(b[3]))
                )
        extra_boxes: list[tuple[float, float, float, float]] = []
        for b_list in large_by_label.values():
            if len(b_list) >= 2:
                ubox = (
                    min(b[0] for b in b_list),
                    min(b[1] for b in b_list),
                    max(b[2] for b in b_list),
                    max(b[3] for b in b_list),
                )
                extra_boxes.append(ubox)

        # --- SAM2 segment + score each candidate -----------------------------
        sam = get_registry().get("sam2")
        best_score = -1.0
        best_mask: np.ndarray | None = None
        best_box: tuple[float, float, float, float] = (0.0, 0.0, float(w_real), float(h_real))

        cand_boxes = extra_boxes + [
            (
                float(det["box_xyxy"][0]),
                float(det["box_xyxy"][1]),
                float(det["box_xyxy"][2]),
                float(det["box_xyxy"][3]),
            )
            for det in candidates
        ]
        from cadsight.models.sam2_model import Sam2Model

        use_batched_sam = isinstance(sam, Sam2Model)
        if use_batched_sam:
            import torch

            with torch.inference_mode():
                sam._predictor.set_image(real_image_rgb)

        for box_tuple in cand_boxes:
            try:
                if use_batched_sam:
                    import torch

                    with torch.inference_mode():
                        box_arr = np.array(box_tuple, dtype=np.float32)
                        masks, scores, _ = sam._predictor.predict(
                            box=box_arr, multimask_output=True
                        )
                    mask = masks[int(np.argmax(scores))].astype(bool)
                else:
                    mask = sam.predict_box(real_image_rgb, box_tuple)
            except Exception as exc:
                logger.warning("SAM2 predict_box failed for box %s: %s", box_tuple, exc)
                continue

            score = _score_mask(mask, cad_silhouette)
            logger.debug("Candidate box %s: score=%.3f", box_tuple, score)

            if score > best_score:
                best_score = score
                best_mask = mask
                best_box = box_tuple

        if best_mask is None:
            raise AlignmentError("SAM2 failed on all candidate boxes.")

        min_score = config.localiser.min_silhouette_score
        if best_score < min_score:
            raise AlignmentError(
                f"Best assembly silhouette score {best_score:.3f} below threshold "
                f"{min_score:.3f}. Use --manual-box or draw a box in the UI."
            )

        logger.info("Assembly localised: score=%.3f box=%s", best_score, best_box)
        return (best_mask, best_box)

    def localise_from_box(
        self,
        real_image_rgb: np.ndarray,
        box_xyxy: tuple[float, float, float, float],
        config: Config,
    ) -> np.ndarray:
        """Segment the assembly from a user-supplied bounding box.

        Args:
            real_image_rgb: (H, W, 3) uint8 RGB photo.
            box_xyxy: Bounding box (x1, y1, x2, y2).
            config: Loaded Config object (unused but kept for interface consistency).

        Returns:
            Boolean (H, W) mask of the segmented assembly.

        Raises:
            AlignmentError: If SAM2 returns an empty mask.
        """
        from cadsight.models.registry import get_registry

        sam = get_registry().get("sam2")
        mask = sam.predict_box(real_image_rgb, box_xyxy)

        if not mask.any():
            raise AlignmentError(
                f"SAM2 returned an empty mask for box {box_xyxy}. "
                "Check that the box contains the assembly."
            )

        return mask


# ---------------------------------------------------------------------------
# Module-level convenience wrapper
# ---------------------------------------------------------------------------


def localise_assembly(
    real_image_rgb: np.ndarray,
    cad_silhouette: np.ndarray,
    config: Config,
) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    """Convenience wrapper for AssemblyLocaliser.localise().

    Args:
        real_image_rgb: (H, W, 3) uint8 RGB photo.
        cad_silhouette: (H_cad, W_cad) bool CAD silhouette mask.
        config: Loaded Config object.

    Returns:
        Tuple of (best_mask, best_box_xyxy).

    Raises:
        AlignmentError: If no good match is found.
    """
    return AssemblyLocaliser().localise(real_image_rgb, cad_silhouette, config)
