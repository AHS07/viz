"""Extract per-part verification signals from candidate masks.

Signals extracted: shape (IoU + area ratio), cad (DINOv2 embedding comparison),
detect (OWLv2 open-vocabulary detection). No part names are referenced.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import cv2
import numpy as np

from cadsight.config import Config
from cadsight.schemas import CadInventory, CadPart, ProjectedPart, Signals

if TYPE_CHECKING:
    from cadsight.models.dinov2_model import Dinov2Model
    from cadsight.models.owlv2_model import Owlv2Model


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two 1-D float32 vectors.

    Args:
        a: First vector.
        b: Second vector.

    Returns:
        Cosine similarity in [-1, 1].
    """
    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    if norm_a < 1e-8 or norm_b < 1e-8:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


def _sigmoid(x: float, scale: float = 1.0) -> float:
    """Apply sigmoid function with optional scale factor.

    Args:
        x: Input value.
        scale: Multiplier applied before sigmoid.

    Returns:
        Value in (0, 1).
    """
    return 1.0 / (1.0 + math.exp(-scale * x))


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


def _box_iou(
    box1: tuple[int, int, int, int],
    box2: tuple[int, int, int, int],
) -> float:
    """IoU between two (x, y, w, h) bounding boxes.

    Args:
        box1: First box as (x, y, w, h).
        box2: Second box as (x, y, w, h).

    Returns:
        IoU in [0, 1].
    """
    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2
    ix1 = max(x1, x2)
    iy1 = max(y1, y2)
    ix2 = min(x1 + w1, x2 + w2)
    iy2 = min(y1 + h1, y2 + h2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area1 = w1 * h1
    area2 = w2 * h2
    union = area1 + area2 - inter
    if union <= 0:
        return 0.0
    return inter / union


def _compute_shape_signal(
    candidate_masks: list[np.ndarray],
    projected: ProjectedPart,
) -> tuple[float, np.ndarray | None]:
    """Compute shape signal as best-candidate (IoU + area ratio) combo.

    For large parts: s_shape = best pixel IoU over all candidates vs projected mask.
    For small parts: s_shape = 0.6 * best_iou + 0.4 * area_ratio.

    Args:
        candidate_masks: List of boolean (H, W) candidate masks.
        projected: ProjectedPart with real_mask and role info (via caller).

    Returns:
        Tuple of (s_shape, best_mask) where best_mask is the mask with the
        highest shape score, or None if no candidates.
    """
    if not candidate_masks:
        return 0.0, None

    proj_area = int(projected.real_mask.sum())
    best_score = -1.0
    best_mask: np.ndarray | None = None

    for cand in candidate_masks:
        iou = _mask_iou(cand, projected.real_mask)
        cand_area = int(cand.sum())
        if proj_area > 0 and cand_area > 0:
            area_ratio = min(cand_area, proj_area) / max(cand_area, proj_area)
        else:
            area_ratio = 0.0
        score = 0.6 * iou + 0.4 * area_ratio
        if score > best_score:
            best_score = score
            best_mask = cand

    return float(best_score), best_mask


def _crop_to_mask(
    image: np.ndarray,
    mask: np.ndarray,
    fallback_bbox: tuple[int, int, int, int],
    target_size: int = 224,
) -> np.ndarray:
    """Crop image to mask bounding box and resize to target_size x target_size.

    Args:
        image: uint8 RGB image (H, W, 3).
        mask: Boolean (H, W) mask.
        fallback_bbox: (x, y, w, h) used when mask has no pixels.
        target_size: Output square size.

    Returns:
        uint8 RGB crop of shape (target_size, target_size, 3).
    """
    if mask.any():
        x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))
        if w < 1:
            w = 1
        if h < 1:
            h = 1
    else:
        x, y, w, h = fallback_bbox
        w = max(w, 1)
        h = max(h, 1)

    h_img, w_img = image.shape[:2]
    x = max(0, min(x, w_img - 1))
    y = max(0, min(y, h_img - 1))
    x2 = min(w_img, x + w)
    y2 = min(h_img, y + h)

    crop = image[y:y2, x:x2]
    if crop.size == 0:
        crop = np.full((target_size, target_size, 3), 127, dtype=np.uint8)
    else:
        crop = cv2.resize(crop, (target_size, target_size), interpolation=cv2.INTER_LINEAR)
    return crop


def extract_signals(
    part: CadPart,
    projected: ProjectedPart,
    candidate_masks: list[np.ndarray],
    real_image: np.ndarray,
    inventory: CadInventory,
    embedder: Dinov2Model,
    detector: Owlv2Model,
    config: Config,
    precomputed_detections: list[dict] | None = None,
) -> tuple[Signals, np.ndarray | None]:
    """Extract shape, cad, and detect signals for one part.

    Large parts (role == 'large') receive only s_shape. Small parts receive
    s_shape, s_cad, and s_detect. Sibling signal is computed separately and
    injected by the pipeline after this function returns.

    Args:
        part: CadPart with reference_crop and geometry.
        projected: ProjectedPart in real-image space.
        candidate_masks: List of boolean (H, W) candidate masks from SAM 2.
        real_image: uint8 RGB real photo (H, W, 3).
        inventory: Full CadInventory used to find the support surface.
        embedder: Loaded Dinov2Model instance.
        detector: Loaded Owlv2Model instance.
        config: Loaded Config.
        precomputed_detections: Optional pre-run OWLv2 detections for the whole
            image. When supplied, detector.detect() is not called again.

    Returns:
        Tuple of (Signals, best_candidate_mask). best_candidate_mask is None when
        no candidates are available.
    """
    # --- Shape signal (all parts) --------------------------------------------
    s_shape, best_mask = _compute_shape_signal(candidate_masks, projected)

    if part.role == "large":
        return Signals(shape=s_shape), best_mask

    # --- Small-part signals ---------------------------------------------------

    # s_cad: embedding comparison
    fallback_bbox = projected.search_window_bbox
    if best_mask is not None:
        real_crop = _crop_to_mask(real_image, best_mask, fallback_bbox)
    else:
        real_crop = _crop_to_mask(
            real_image,
            np.zeros(real_image.shape[:2], dtype=bool),
            fallback_bbox,
        )

    # Embed the real crop
    real_emb = embedder.embed([real_crop])[0]  # (1536,)

    # CAD reference crop is already 224x224 (or close to it); use directly
    cad_ref_crop = part.reference_crop
    cad_emb = embedder.embed([cad_ref_crop])[0]  # (1536,)

    # Background sample: find support surface region, exclude small parts
    bg_emb = _extract_background_embedding(
        part=part,
        projected=projected,
        real_image=real_image,
        inventory=inventory,
        all_projected={projected.stencil_value: projected},
        embedder=embedder,
    )

    raw_cad = _cosine_sim(real_emb, cad_emb) - _cosine_sim(real_emb, bg_emb)
    s_cad = _sigmoid(raw_cad, config.fusion.cad_sigmoid_scale)

    # s_detect: OWLv2 detection score within search window
    if precomputed_detections is not None:
        detections = precomputed_detections
    else:
        detections = detector.detect(real_image, config.detect.prompts, score_threshold=0.05)
    sw = projected.search_window_bbox  # (x, y, w, h)
    s_detect = 0.0
    for det in detections:
        x1, y1, x2, y2 = det["box_xyxy"]
        det_xywh = (int(x1), int(y1), int(x2 - x1), int(y2 - y1))
        iou = _box_iou(sw, det_xywh)
        if iou > 0.1:
            s_detect = max(s_detect, float(det["score"]))

    return Signals(cad=s_cad, shape=s_shape, detect=s_detect), best_mask


def _extract_background_embedding(
    part: CadPart,
    projected: ProjectedPart,
    real_image: np.ndarray,
    inventory: CadInventory,
    all_projected: dict[int, ProjectedPart],
    embedder: Dinov2Model,
) -> np.ndarray:
    """Extract a background reference embedding for the given part.

    Strategy: find the projected support surface mask, subtract all small-part
    projected regions. If support is unavailable, use the ring outside all small
    projected masks within the search window.

    Args:
        part: CadPart whose background we are sampling.
        projected: ProjectedPart for the given part.
        real_image: uint8 RGB real photo (H, W, 3).
        inventory: Full CadInventory with all parts.
        all_projected: Dict of all currently projected parts (may be partial).
        embedder: Loaded Dinov2Model instance.

    Returns:
        1-D float32 embedding of shape (1536,).
    """
    real_h, real_w = real_image.shape[:2]
    fallback_bbox = projected.search_window_bbox

    # Build combined small-part exclusion mask
    small_exclusion = np.zeros((real_h, real_w), dtype=bool)
    for other_sv, other_proj in all_projected.items():
        if other_sv == part.stencil_value:
            continue
        other_cad_part = next((p for p in inventory.parts if p.stencil_value == other_sv), None)
        if other_cad_part is not None and other_cad_part.role == "small":
            small_exclusion |= other_proj.real_mask

    # Try support surface
    bg_mask: np.ndarray | None = None
    if part.support_stencil is not None:
        support_proj = all_projected.get(part.support_stencil)
        if support_proj is not None:
            candidate_bg = support_proj.real_mask & ~small_exclusion
            if candidate_bg.any():
                bg_mask = candidate_bg

    if bg_mask is None:
        # Ring outside all small-part regions within search window
        sw_x, sw_y, sw_w, sw_h = fallback_bbox
        window_mask = np.zeros((real_h, real_w), dtype=bool)
        window_mask[sw_y : sw_y + sw_h, sw_x : sw_x + sw_w] = True
        ring_mask = window_mask & ~small_exclusion & ~projected.real_mask
        if ring_mask.any():
            bg_mask = ring_mask

    if bg_mask is None or not bg_mask.any():
        # Last resort: neutral grey crop
        bg_crop = np.full((224, 224, 3), 127, dtype=np.uint8)
        return embedder.embed([bg_crop])[0]

    bg_crop = _crop_to_mask(real_image, bg_mask, fallback_bbox)
    return embedder.embed([bg_crop])[0]
