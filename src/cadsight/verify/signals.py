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
    effective_mask: np.ndarray | None = None,
) -> tuple[float, np.ndarray | None]:
    """Compute shape signal as best-candidate (IoU + area ratio) combo.

    Uses bounding-box slicing (fast C++ cv2.boundingRect) and evaluates both
    direct pixel IoU and centroid-aligned shifted IoU within search_window_bbox
    so small parallax/alignment offsets inside the search window do not crush
    shape agreement.

    Args:
        candidate_masks: List of boolean (H, W) candidate masks.
        projected: ProjectedPart with real_mask and search_window_bbox.
        effective_mask: Optional filled reference mask (e.g., union of a support
            part and children sitting on top of it) scored alongside real_mask.

    Returns:
        Tuple of (s_shape, best_mask) where best_mask is the mask with the
        highest shape score, or None if no candidates.
    """
    if not candidate_masks or projected.real_mask is None:
        return 0.0, None

    pm = projected.real_mask
    proj_area = int(pm.sum())
    if proj_area == 0:
        return 0.0, None

    px1, py1, pw, ph = cv2.boundingRect(pm.astype(np.uint8))
    px2, py2 = px1 + pw, py1 + ph
    p_patch = pm[py1:py2, px1:px2]

    eff_pm = effective_mask if effective_mask is not None else None
    if eff_pm is not None:
        eff_area = int(eff_pm.sum())
        ex1, ey1, ew, eh = cv2.boundingRect(eff_pm.astype(np.uint8))
        ex2, ey2 = ex1 + ew, ey1 + eh
        e_patch = eff_pm[ey1:ey2, ex1:ex2]
    else:
        eff_area = 0
        ex1 = ey1 = ex2 = ey2 = 0
        e_patch = p_patch

    pcx, pcy = projected.real_centroid
    sw_x, sw_y, sw_w, sw_h = projected.search_window_bbox
    max_r = max(1.0, 0.5 * math.hypot(sw_w, sw_h))
    h_img, w_img = pm.shape

    def _score_against(
        cand: np.ndarray,
        cand_area: int,
        cx1: int,
        cy1: int,
        cx2: int,
        cy2: int,
        ccx: float,
        ccy: float,
        ref: np.ndarray,
        ref_area: int,
        rx1: int,
        ry1: int,
        rx2: int,
        ry2: int,
        r_patch: np.ndarray,
    ) -> float:
        area_ratio = min(cand_area, ref_area) / max(cand_area, ref_area)
        ix1, iy1 = max(rx1, cx1), max(ry1, cy1)
        ix2, iy2 = min(rx2, cx2), min(ry2, cy2)
        if ix2 > ix1 and iy2 > iy1:
            inter = int(np.logical_and(ref[iy1:iy2, ix1:ix2], cand[iy1:iy2, ix1:ix2]).sum())
            direct_iou = inter / (ref_area + cand_area - inter)
        else:
            direct_iou = 0.0

        eff_iou = direct_iou
        if area_ratio >= 0.15 and sw_x <= ccx <= sw_x + sw_w and sw_y <= ccy <= sw_y + sw_h:
            dx = int(round(ccx - pcx))
            dy = int(round(ccy - pcy))
            dist = math.hypot(ccx - pcx, ccy - pcy)
            nx1, ny1, nx2, ny2 = rx1 + dx, ry1 + dy, rx2 + dx, ry2 + dy
            sx1, sy1 = max(0, nx1, cx1), max(0, ny1, cy1)
            sx2, sy2 = min(w_img, nx2, cx2), min(h_img, ny2, cy2)
            if sx2 > sx1 and sy2 > sy1:
                sh_inter = int(
                    np.logical_and(
                        r_patch[sy1 - ny1 : sy2 - ny1, sx1 - nx1 : sx2 - nx1],
                        cand[sy1:sy2, sx1:sx2],
                    ).sum()
                )
                sh_iou = sh_inter / (ref_area + cand_area - sh_inter)
                dist_factor = max(0.3, 1.0 - 0.5 * (dist / max_r))
                eff_iou = max(direct_iou, sh_iou * dist_factor)

        return 0.6 * eff_iou + 0.4 * area_ratio

    best_score = -1.0
    best_mask: np.ndarray | None = None

    for cand in candidate_masks:
        u8 = cand.view(np.uint8) if cand.dtype == np.bool_ else cand.astype(np.uint8)
        cx1, cy1, cw, ch = cv2.boundingRect(u8)
        if cw == 0 or ch == 0:
            continue
        cx2, cy2 = cx1 + cw, cy1 + ch
        cand_sub = cand[cy1:cy2, cx1:cx2]
        cand_area = int(cand_sub.sum())
        if cand_area == 0:
            continue
        ccx = cx1 + cw * 0.5
        ccy = cy1 + ch * 0.5

        score = _score_against(
            cand,
            cand_area,
            cx1,
            cy1,
            cx2,
            cy2,
            ccx,
            ccy,
            pm,
            proj_area,
            px1,
            py1,
            px2,
            py2,
            p_patch,
        )
        if eff_pm is not None and eff_area > proj_area:
            score_eff = _score_against(
                cand,
                cand_area,
                cx1,
                cy1,
                cx2,
                cy2,
                ccx,
                ccy,
                eff_pm,
                eff_area,
                ex1,
                ey1,
                ex2,
                ey2,
                e_patch,
            )
            score = max(score, score_eff)

        if score > best_score:
            best_score = score
            best_mask = cand

    return float(max(0.0, best_score)), best_mask


def calibrate_detect_score(raw_score: float) -> float:
    """Calibrate raw OWLv2 objectness score globally into [0, 1].

    Raw OWLv2 logits on full-scene industrial images typically lie in 0.05..0.25
    for small fasteners; scaling by 5.0 maps typical 0.12..0.20 detections into
    0.60..1.00 while keeping absent/near-zero boxes low.
    """
    if raw_score <= 0.0:
        return 0.0
    return float(min(1.0, raw_score * 5.0))


def extract_clean_bg_crop(
    image: np.ndarray,
    bg_mask: np.ndarray,
    fallback_bbox: tuple[int, int, int, int],
    target_size: int = 224,
) -> np.ndarray:
    """Extract an unobstructed rectangular background patch inside bg_mask.

    Finds the largest inscribed square inside bg_mask via distance transform so
    DINOv2 never sees an artificial masked hole or foreground part pixels.
    """
    if not bg_mask.any():
        return np.full((target_size, target_size, 3), 127, dtype=np.uint8)
    bx, by, bw, bh = cv2.boundingRect(bg_mask.astype(np.uint8))
    if bw > 0 and bh > 0:
        sub = bg_mask[by : by + bh, bx : bx + bw].astype(np.uint8)
        dist_map = cv2.distanceTransform(sub, cv2.DIST_L2, 5)
        max_r = float(dist_map.max())
        if max_r >= 6.0:
            my, mx = np.unravel_index(np.argmax(dist_map), dist_map.shape)
            half = max(4, int(max_r * 0.7))
            py1 = max(0, by + int(my) - half)
            py2 = min(image.shape[0], by + int(my) + half + 1)
            px1 = max(0, bx + int(mx) - half)
            px2 = min(image.shape[1], bx + int(mx) + half + 1)
            patch = image[py1:py2, px1:px2]
            if patch.size > 0:
                return cv2.resize(patch, (target_size, target_size), interpolation=cv2.INTER_LINEAR)
    pts = image[bg_mask]
    side = int(math.sqrt(len(pts)))
    if side >= 8:
        tile = pts[: side * side].reshape(side, side, 3)
        return cv2.resize(tile, (target_size, target_size), interpolation=cv2.INTER_LINEAR)
    return _crop_to_mask(image, bg_mask, fallback_bbox, target_size=target_size, mask_fill=True)


def _crop_to_mask(
    image: np.ndarray,
    mask: np.ndarray,
    fallback_bbox: tuple[int, int, int, int],
    target_size: int = 224,
    mask_fill: bool = False,
) -> np.ndarray:
    """Crop image to mask bounding box and resize to target_size x target_size.

    Args:
        image: uint8 RGB image (H, W, 3).
        mask: Boolean (H, W) mask.
        fallback_bbox: (x, y, w, h) used when mask has no pixels.
        target_size: Output square size.
        mask_fill: If True, fill pixels outside mask with the mean RGB of
            pixels inside mask (used for clean background sampling).

    Returns:
        uint8 RGB crop of shape (target_size, target_size, 3).
    """
    has_mask = bool(mask.any())
    if has_mask:
        x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))
        w = max(w, 1)
        h = max(h, 1)
    else:
        x, y, w, h = fallback_bbox
        w = max(w, 1)
        h = max(h, 1)

    h_img, w_img = image.shape[:2]
    x = max(0, min(x, w_img - 1))
    y = max(0, min(y, h_img - 1))
    x2 = min(w_img, x + w)
    y2 = min(h_img, y + h)

    crop = image[y:y2, x:x2].copy()
    if crop.size == 0:
        return np.full((target_size, target_size, 3), 127, dtype=np.uint8)

    if mask_fill and has_mask:
        sub_mask = mask[y:y2, x:x2]
        if sub_mask.any() and not sub_mask.all():
            mean_rgb = crop[sub_mask].mean(axis=0).astype(np.uint8)
            crop[~sub_mask] = mean_rgb

    return cv2.resize(crop, (target_size, target_size), interpolation=cv2.INTER_LINEAR)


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

    s_detect = calibrate_detect_score(s_detect)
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

    bg_crop = _crop_to_mask(real_image, bg_mask, fallback_bbox, mask_fill=True)
    return embedder.embed([bg_crop])[0]
