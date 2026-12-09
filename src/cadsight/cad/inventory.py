"""Build the CAD inventory from a decoded stencil map and render image.

CRITICAL: Do NOT import from cad.naming or any module containing name-based logic.
Role is derived from area ratio only. part_type_id is None in Phase 1.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import cv2
import numpy as np

from cadsight.config import Config, get_config
from cadsight.schemas import CadInventory, CadPart, JsonPart
from cadsight.utils.logging import get_logger

if TYPE_CHECKING:
    from cadsight.models.dinov2_model import Dinov2Model

logger = get_logger("cad.inventory")


def _make_reference_crop(
    render: np.ndarray,
    mask_px: np.ndarray,
    bbox: tuple[int, int, int, int],
) -> np.ndarray:
    """Extract a square reference crop of the part from the render.

    Non-part pixels inside the crop are replaced with neutral grey (127).
    The crop is padded to a square if the bounding box is not square.

    Args:
        render: (H, W, 3) uint8 CAD render.
        mask_px: (H, W) bool array; True where this part exists.
        bbox: (x, y, w, h) bounding box of the part.

    Returns:
        (S, S, 3) uint8 numpy array where S = max(w, h).
    """
    x, y, w, h = bbox
    # Clip to image bounds
    x = max(0, x)
    y = max(0, y)
    x2 = min(render.shape[1], x + w)
    y2 = min(render.shape[0], y + h)

    crop = render[y:y2, x:x2].copy()
    part_mask_crop = mask_px[y:y2, x:x2]

    # Fill non-part pixels with neutral grey
    crop[~part_mask_crop] = 127

    # Pad to square
    h_crop, w_crop = crop.shape[:2]
    side = max(h_crop, w_crop)
    if h_crop != side or w_crop != side:
        padded = np.full((side, side, 3), 127, dtype=np.uint8)
        pad_y = (side - h_crop) // 2
        pad_x = (side - w_crop) // 2
        padded[pad_y : pad_y + h_crop, pad_x : pad_x + w_crop] = crop
        return padded

    return crop


def _find_support_stencil(
    stencil_map: np.ndarray,
    mask_px: np.ndarray,
    own_stencil: int,
    support_ring_px: int,
) -> int | None:
    """Find the stencil value that most frequently surrounds this part.

    Dilates the part mask by support_ring_px and samples the ring region.

    Args:
        stencil_map: (H, W) int32 stencil map.
        mask_px: (H, W) bool mask of this part.
        own_stencil: The stencil value of this part (excluded from ring sampling).
        support_ring_px: Dilation radius in pixels.

    Returns:
        The most common neighbouring stencil value, or None if the ring is empty.
    """
    kernel_size = 2 * support_ring_px + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    dilated = cv2.dilate(mask_px.astype(np.uint8), kernel, iterations=1).astype(bool)
    ring = dilated & ~mask_px

    ring_values = stencil_map[ring]
    ring_values = ring_values[ring_values > 0]
    ring_values = ring_values[ring_values != own_stencil]

    if ring_values.size == 0:
        return None

    unique, counts = np.unique(ring_values, return_counts=True)
    return int(unique[np.argmax(counts)])


def build_inventory(
    stencil_map: np.ndarray,
    parts: list[JsonPart],
    render: np.ndarray,
    case_id: str,
) -> CadInventory:
    """Build the CAD inventory from a decoded stencil map and render.

    Args:
        stencil_map: 2D int32 array in render space (output of decode_mask).
        parts: List of JSON parts.
        render: CAD render image as (H, W, 3) uint8 numpy array.
        case_id: Case identifier string.

    Returns:
        CadInventory with per-part geometry, visibility, and reference crops.
    """
    config = get_config()
    render_h, render_w = stencil_map.shape[:2]

    # --- Assembly silhouette -------------------------------------------------
    silhouette = stencil_map > 0
    silhouette_area_px = int(silhouette.sum())

    # --- Per-part processing -------------------------------------------------
    min_visible_px = max(1, int(render_h * render_w * config.inventory.min_visible_px_ratio))
    # Filter out rasterisation edge-bleed / Z-fighting speckles smaller than 25% of
    # the visibility threshold so scattered 1-pixel leaks do not inflate area or bbox.
    min_cc_px = max(1, min_visible_px // 4)
    cleaned_stencil_map = stencil_map.copy()

    cad_parts: list[CadPart] = []

    for part in parts:
        sv = part.stencil_value
        raw_mask = stencil_map == sv
        if raw_mask.any() and min_cc_px > 1:
            raw_u8 = raw_mask.view(np.uint8)
            rx, ry, rw, rh = cv2.boundingRect(raw_u8)
            sub_raw = raw_u8[ry : ry + rh, rx : rx + rw]
            n_cc, cc_labels, cc_stats, _ = cv2.connectedComponentsWithStats(sub_raw, connectivity=8)
            valid_ids = [
                cid for cid in range(1, n_cc) if int(cc_stats[cid, cv2.CC_STAT_AREA]) >= min_cc_px
            ]
            if len(valid_ids) == n_cc - 1:
                mask_px = raw_mask
            elif valid_ids:
                mask_px = np.zeros_like(raw_mask, dtype=bool)
                mask_px[ry : ry + rh, rx : rx + rw] = np.isin(cc_labels, valid_ids)
                cleaned_stencil_map[raw_mask & ~mask_px] = 0
            else:
                mask_px = np.zeros_like(raw_mask, dtype=bool)
                cleaned_stencil_map[raw_mask] = 0
        else:
            mask_px = raw_mask
        area_px = int(mask_px.sum())

        if area_px < min_visible_px:
            cad_parts.append(
                CadPart(
                    stencil_value=sv,
                    name=part.name,
                    display_type=part.name,  # raw name, display only
                    instance_index=None,
                    visibility="not_verifiable",
                    area_px=area_px,
                    bbox=(0, 0, 0, 0),
                    centroid=(0.0, 0.0),
                    contour=[],
                    support_stencil=None,
                    role="small",
                    part_type_id=None,
                    reference_crop=np.zeros((1, 1, 3), dtype=np.uint8),
                )
            )
            continue

        # Bounding box
        x, y, w, h = cv2.boundingRect(mask_px.astype(np.uint8))

        # Centroid
        ys, xs = np.where(mask_px)
        centroid = (float(xs.mean()), float(ys.mean()))

        # Largest contour
        contours, _ = cv2.findContours(
            mask_px.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if contours:
            largest = max(contours, key=cv2.contourArea)
            contour_pts = [(int(pt[0][0]), int(pt[0][1])) for pt in largest]
        else:
            contour_pts = []

        # Role from area ratio only (no name parsing)
        role: str
        if silhouette_area_px > 0:
            ratio = area_px / silhouette_area_px
            role = "large" if ratio >= config.inventory.large_area_ratio else "small"
        else:
            role = "small"

        # Reference crop
        reference_crop = _make_reference_crop(render, mask_px, (x, y, w, h))

        # Support stencil
        support_stencil = _find_support_stencil(
            cleaned_stencil_map,
            mask_px,
            sv,
            config.inventory.support_ring_px,
        )

        cad_parts.append(
            CadPart(
                stencil_value=sv,
                name=part.name,
                display_type=part.name,  # raw name; naming.normalise is display-only
                instance_index=None,
                visibility="visible",
                area_px=area_px,
                bbox=(x, y, w, h),
                centroid=centroid,
                contour=contour_pts,
                support_stencil=support_stencil,
                role=role,
                part_type_id=None,
                reference_crop=reference_crop,
            )
        )

    logger.info(
        "case_id=%s: %d parts total, %d visible, %d not_verifiable",
        case_id,
        len(cad_parts),
        sum(1 for p in cad_parts if p.visibility == "visible"),
        sum(1 for p in cad_parts if p.visibility == "not_verifiable"),
    )

    return CadInventory(
        case_id=case_id,
        render_shape=(render_h, render_w),
        silhouette_area_px=silhouette_area_px,
        parts=cad_parts,
        silhouette=silhouette,
        stencil_map=cleaned_stencil_map,
    )


def assign_part_type_ids(
    inventory: CadInventory,
    embedder: Dinov2Model,
    config: Config,
) -> CadInventory:
    """Cluster visible parts by visual similarity and assign integer part_type_id.

    Uses DINOv2 embeddings of reference crops and agglomerative clustering with
    cosine distance. Names are never used. Not-visible parts keep part_type_id=None.

    Args:
        inventory: CadInventory with part_type_id=None for all parts.
        embedder: Loaded Dinov2Model instance.
        config: Loaded Config with inventory.cad_cluster_distance threshold.

    Returns:
        New CadInventory with part_type_id set to an integer cluster label for
        all visible parts.
    """
    from sklearn.cluster import AgglomerativeClustering

    visible_parts = [p for p in inventory.parts if p.visibility == "visible"]

    if len(visible_parts) < 2:
        updated_parts = []
        for p in inventory.parts:
            if p.visibility == "visible":
                updated_parts.append(p.model_copy(update={"part_type_id": 0}))
            else:
                updated_parts.append(p)
        return inventory.model_copy(update={"parts": updated_parts})

    crops = [p.reference_crop for p in visible_parts]
    embeddings = embedder.embed(crops)  # (N, 1536) float32

    clustering = AgglomerativeClustering(
        n_clusters=None,
        metric="cosine",
        linkage="average",
        distance_threshold=config.inventory.cad_cluster_distance,
    ).fit(embeddings)

    labels: list[int] = clustering.labels_.tolist()

    stencil_to_label: dict[int, int] = {
        p.stencil_value: label for p, label in zip(visible_parts, labels, strict=False)
    }

    updated_parts = []
    for p in inventory.parts:
        if p.visibility == "visible":
            updated_parts.append(
                p.model_copy(update={"part_type_id": stencil_to_label[p.stencil_value]})
            )
        else:
            updated_parts.append(p)

    logger.info(
        "case_id=%s: assigned part_type_id to %d visible parts (%d clusters)",
        inventory.case_id,
        len(visible_parts),
        len(set(labels)),
    )

    return inventory.model_copy(update={"parts": updated_parts})
