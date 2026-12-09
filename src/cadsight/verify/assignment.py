"""One-to-one assignment of candidate masks to present parts.

Uses the Hungarian algorithm (scipy.optimize.linear_sum_assignment) to enforce
that each candidate mask is used by at most one part. Parts that lose their
assigned candidate are re-evaluated as 'uncertain'.

Assignment is skipped entirely when amg.use_amg is False.
"""

from __future__ import annotations

import cv2
import numpy as np

from cadsight.config import Config
from cadsight.schemas import PartResult, ProjectedPart


def _mask_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    """Pixel IoU between two boolean masks.

    Args:
        mask_a: Boolean (H, W) array.
        mask_b: Boolean (H, W) array.

    Returns:
        IoU in [0, 1].
    """
    a = mask_a.astype(bool)
    b = mask_b.astype(bool)
    intersection = int(np.logical_and(a, b).sum())
    union = int(np.logical_or(a, b).sum())
    if union == 0:
        return 0.0
    return intersection / union


def _centroid(mask: np.ndarray) -> tuple[float, float]:
    """Compute (cx, cy) centroid of a boolean mask.

    Args:
        mask: Boolean (H, W) array.

    Returns:
        (cx, cy). Returns (0.0, 0.0) if mask is empty.
    """
    ys, xs = np.where(mask.astype(bool))
    if len(xs) == 0:
        return (0.0, 0.0)
    return (float(xs.mean()), float(ys.mean()))


def _mask_bbox_and_centroid(
    mask: np.ndarray,
) -> tuple[tuple[int, int, int, int], tuple[float, float], int]:
    """Compute (x1, y1, x2, y2), (cx, cy), and pixel area via fast C++ boundingRect/moments."""
    u8 = mask.view(np.uint8) if mask.dtype == np.bool_ else mask.astype(np.uint8)
    x, y, w, h = cv2.boundingRect(u8)
    if w == 0 or h == 0:
        return (0, 0, 0, 0), (0.0, 0.0), 0
    sub = u8[y : y + h, x : x + w]
    m = cv2.moments(sub, binaryImage=True)
    area = int(m["m00"])
    if area == 0:
        return (0, 0, 0, 0), (0.0, 0.0), 0
    cx = x + m["m10"] / m["m00"]
    cy = y + m["m01"] / m["m00"]
    return (x, y, x + w, y + h), (float(cx), float(cy)), area


def _fast_mask_iou(
    mask_a: np.ndarray,
    box_a: tuple[int, int, int, int],
    area_a: int,
    mask_b: np.ndarray,
    box_b: tuple[int, int, int, int],
    area_b: int,
) -> float:
    """Fast pixel IoU using precomputed bounding boxes."""
    if area_a == 0 or area_b == 0:
        return 0.0
    ix1 = max(box_a[0], box_b[0])
    iy1 = max(box_a[1], box_b[1])
    ix2 = min(box_a[2], box_b[2])
    iy2 = min(box_a[3], box_b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = int(np.logical_and(mask_a[iy1:iy2, ix1:ix2], mask_b[iy1:iy2, ix1:ix2]).sum())
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def assign(
    part_results: list[PartResult],
    projected: dict[int, ProjectedPart],
    config: Config,
) -> list[PartResult]:
    """Enforce one-to-one assignment between present parts and candidate masks.

    For each part marked 'present' that has a best_candidate_mask, we build a
    cost matrix and solve with the Hungarian algorithm. Parts that do not get a
    unique candidate are re-evaluated as 'uncertain'.

    Args:
        part_results: List of PartResult objects from fusion.
        projected: Dict of ProjectedPart objects keyed by stencil_value.
        config: Loaded Config with amg.use_amg flag.

    Returns:
        Updated list of PartResult objects.
    """
    from scipy.optimize import linear_sum_assignment

    present_indices = [
        i
        for i, r in enumerate(part_results)
        if r.status == "present" and r.best_candidate_mask is not None
    ]

    if len(present_indices) < 2:
        return part_results

    part_to_mask_idx: dict[int, int] = {}
    unique_masks: list[np.ndarray] = []
    unique_meta: list[tuple[tuple[int, int, int, int], tuple[float, float], int]] = []
    unique_owners: list[list[int]] = []

    for i in present_indices:
        mask = part_results[i].best_candidate_mask
        if mask is None:
            continue
        box_m, cent_m, area_m = _mask_bbox_and_centroid(mask)
        p_i = part_results[i].part
        assigned_idx = None
        for mi, existing in enumerate(unique_masks):
            is_nested = all(
                part_results[oidx].part.support_stencil == p_i.stencil_value
                or p_i.support_stencil == part_results[oidx].part.stencil_value
                for oidx in unique_owners[mi]
            )
            if is_nested:
                continue
            box_e, _, area_e = unique_meta[mi]
            if _fast_mask_iou(mask, box_m, area_m, existing, box_e, area_e) > 0.5:
                assigned_idx = mi
                break
        if assigned_idx is None:
            assigned_idx = len(unique_masks)
            unique_masks.append(mask)
            unique_meta.append((box_m, cent_m, area_m))
            unique_owners.append([i])
        else:
            unique_owners[assigned_idx].append(i)
        part_to_mask_idx[i] = assigned_idx

    n_parts = len(present_indices)
    n_masks = len(unique_masks)
    size = max(n_parts, n_masks)

    _LARGE = 1e6
    cost = np.full((n_parts, size), _LARGE, dtype=np.float64)

    proj_meta: dict[int, tuple[tuple[int, int, int, int], int]] = {}
    for result_idx in present_indices:
        sv = part_results[result_idx].part.stencil_value
        proj = projected.get(sv)
        if proj is not None and proj.real_mask is not None:
            pb, _, pa = _mask_bbox_and_centroid(proj.real_mask)
            proj_meta[sv] = (pb, pa)

    for pi, result_idx in enumerate(present_indices):
        result = part_results[result_idx]
        sv = result.part.stencil_value
        proj = projected.get(sv)

        for mi, cand_mask in enumerate(unique_masks):
            box_c, (cand_cx, cand_cy), area_c = unique_meta[mi]
            if proj is not None:
                proj_cx, proj_cy = proj.real_centroid
            else:
                proj_cx, proj_cy = cand_cx, cand_cy

            dist = float(np.sqrt((proj_cx - cand_cx) ** 2 + (proj_cy - cand_cy) ** 2))
            if proj is not None and proj.real_mask is not None and sv in proj_meta:
                pb, pa = proj_meta[sv]
                iou = _fast_mask_iou(cand_mask, box_c, area_c, proj.real_mask, pb, pa)
            else:
                iou = 0.0

            cost[pi, mi] = dist + (1.0 - iou)

    row_ind, col_ind = linear_sum_assignment(cost)

    # Determine which present parts got a valid assignment
    assigned_result_indices: set[int] = set()
    for pi, mi in zip(row_ind, col_ind, strict=False):
        if mi < n_masks and cost[pi, mi] < _LARGE:
            assigned_result_indices.add(present_indices[pi])

    # Re-evaluate unassigned present parts as 'uncertain'
    updated: list[PartResult] = []
    for i, result in enumerate(part_results):
        if i in present_indices and i not in assigned_result_indices:
            updated.append(
                result.model_copy(
                    update={
                        "status": "uncertain",
                        "reason": (
                            result.reason
                            + " Re-evaluated uncertain: candidate mask claimed by another part."
                        ),
                    }
                )
            )
        else:
            updated.append(result)

    return updated
