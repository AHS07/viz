"""One-to-one assignment of candidate masks to present parts.

Uses the Hungarian algorithm (scipy.optimize.linear_sum_assignment) to enforce
that each candidate mask is used by at most one part. Parts that lose their
assigned candidate are re-evaluated as 'uncertain'.

Assignment is skipped entirely when amg.use_amg is False.
"""

from __future__ import annotations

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


def assign(
    part_results: list[PartResult],
    projected: dict[int, ProjectedPart],
    config: Config,
) -> list[PartResult]:
    """Enforce one-to-one assignment between present parts and candidate masks.

    For each part marked 'present' that has a best_candidate_mask, we build a
    cost matrix and solve with the Hungarian algorithm. Parts that do not get a
    unique candidate are re-evaluated as 'uncertain'.

    Assignment is skipped entirely when config.amg.use_amg is False, since
    without AMG each part already has an independent SAM2 point-prompt result.

    Args:
        part_results: List of PartResult objects from fusion.
        projected: Dict of ProjectedPart objects keyed by stencil_value.
        config: Loaded Config with amg.use_amg flag.

    Returns:
        Updated list of PartResult objects. If use_amg is False, returns the
        input list unchanged.
    """
    from scipy.optimize import linear_sum_assignment

    if not config.amg.use_amg:
        return part_results

    # Collect present parts that have a candidate mask
    present_indices = [
        i
        for i, r in enumerate(part_results)
        if r.status == "present" and r.best_candidate_mask is not None
    ]

    if len(present_indices) < 2:
        # Nothing to disambiguate
        return part_results

    # Collect unique candidate masks referenced by present parts
    unique_masks: list[np.ndarray] = []
    seen_ids: list[int] = []
    for i in present_indices:
        mask = part_results[i].best_candidate_mask
        mask_id = id(mask)
        if mask_id not in seen_ids:
            seen_ids.append(mask_id)
            unique_masks.append(mask)  # type: ignore[arg-type]

    n_parts = len(present_indices)
    n_masks = len(unique_masks)
    size = max(n_parts, n_masks)

    # Build cost matrix (n_parts x size), pad with large cost
    _LARGE = 1e6
    cost = np.full((n_parts, size), _LARGE, dtype=np.float64)

    for pi, result_idx in enumerate(present_indices):
        result = part_results[result_idx]
        sv = result.part.stencil_value
        proj = projected.get(sv)

        for mi, cand_mask in enumerate(unique_masks):
            # Layout centroid distance
            if proj is not None:
                proj_cx, proj_cy = proj.real_centroid
            else:
                proj_cx, proj_cy = _centroid(cand_mask)

            cand_cx, cand_cy = _centroid(cand_mask)
            dist = float(np.sqrt((proj_cx - cand_cx) ** 2 + (proj_cy - cand_cy) ** 2))

            # Mask IoU
            iou = _mask_iou(cand_mask, proj.real_mask) if proj is not None else 0.0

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
