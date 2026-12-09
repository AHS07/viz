"""Overlay drawing functions for CADSight visualisations.

Three overlay types:
  - cad_overlay: draw part statuses on the CAD render.
  - real_overlay: draw part statuses on the real photo.
  - alignment_overlay: blend CAD render onto real photo at 50% alpha.

No part names are referenced in algorithmic code; display labels come from
palette.format_part_label (permitted display-only site).
"""

from __future__ import annotations

import cv2
import numpy as np

from cadsight.schemas import CadInventory, CadPart, PartResult, ProjectedPart
from cadsight.viz.palette import STATUS_COLORS, format_part_label


def cad_overlay(
    render: np.ndarray,
    inventory: CadInventory,
    results: list[PartResult],
) -> np.ndarray:
    """Draw part verification results on a copy of the CAD render.

    For each visible part result, draws its contour in the colour matching its
    status. Collects not_verifiable parts and draws a small legend box in the
    top-left corner listing their names.

    Args:
        render: (H, W, 3) uint8 RGB CAD render image.
        inventory: CadInventory providing part geometry (unused directly;
            geometry comes from result.part).
        results: List of PartResult objects with part geometry and status.

    Returns:
        (H, W, 3) uint8 RGB image with contours and legend drawn.
    """
    out = render.copy()
    not_verifiable_parts: list[CadPart] = []

    for result in results:
        part = result.part
        color = STATUS_COLORS.get(result.status, (120, 120, 120))

        if result.status == "not_verifiable":
            not_verifiable_parts.append(part)
            continue

        if not part.contour:
            continue

        pts = np.array(part.contour, dtype=np.int32).reshape((-1, 1, 2))
        cv2.drawContours(out, [pts], contourIdx=-1, color=color, thickness=2)

    # Legend for not_verifiable parts
    if not_verifiable_parts:
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.4
        thickness = 1
        line_height = 14
        padding = 4

        labels = [format_part_label(p) for p in not_verifiable_parts]
        max_label_len = max(len(lb) for lb in labels) if labels else 0
        box_w = max(120, max_label_len * 6 + 2 * padding)
        box_h = len(labels) * line_height + 2 * padding + line_height

        # Draw semi-transparent background rectangle
        overlay = out.copy()
        cv2.rectangle(overlay, (0, 0), (box_w, box_h), (40, 40, 40), thickness=-1)
        cv2.addWeighted(overlay, 0.6, out, 0.4, 0, out)

        # Title
        cv2.putText(
            out,
            "Not Verifiable:",
            (padding, padding + 10),
            font,
            font_scale,
            (200, 200, 200),
            thickness,
            cv2.LINE_AA,
        )

        nv_color = STATUS_COLORS["not_verifiable"]
        for i, label in enumerate(labels):
            y = padding + (i + 2) * line_height
            cv2.putText(
                out,
                label,
                (padding, y),
                font,
                font_scale,
                nv_color,
                thickness,
                cv2.LINE_AA,
            )

    return out


def _draw_dashed_contour(
    img: np.ndarray,
    contour: np.ndarray,
    color: tuple[int, int, int],
    thickness: int = 2,
    dash_px: int = 12,
    gap_px: int = 8,
) -> None:
    """Draw a closed contour with dashed segments."""
    pts = contour.reshape(-1, 2)
    n = len(pts)
    if n < 2:
        return
    draw = True
    acc = 0.0
    for i in range(n):
        p1 = pts[i].astype(np.float64)
        p2 = pts[(i + 1) % n].astype(np.float64)
        seg_vec = p2 - p1
        seg_len = float(np.linalg.norm(seg_vec))
        if seg_len < 1e-6:
            continue
        dir_vec = seg_vec / seg_len
        pos = 0.0
        while pos < seg_len:
            limit = dash_px if draw else gap_px
            step = min(limit - acc, seg_len - pos)
            if draw:
                q1 = tuple(np.round(p1 + dir_vec * pos).astype(int))
                q2 = tuple(np.round(p1 + dir_vec * (pos + step)).astype(int))
                cv2.line(img, q1, q2, color, thickness, cv2.LINE_AA)
            pos += step
            acc += step
            if acc >= limit - 1e-6:
                acc = 0.0
                draw = not draw


def real_overlay(
    real_image: np.ndarray,
    results: list[PartResult],
    projected: dict[int, ProjectedPart],
) -> np.ndarray:
    """Draw part verification results on a copy of the real photo.

    For present parts: draws the real_polygon as a solid contour.
    For missing parts: draws the projected mask contour as a dashed-style contour.
    For uncertain parts: draws the real_polygon or projected contour in amber.
    Adds a text label at each part's centroid.

    Args:
        real_image: (H, W, 3) uint8 RGB real photo.
        results: List of PartResult objects.
        projected: Dict mapping stencil_value to ProjectedPart.

    Returns:
        (H, W, 3) uint8 RGB image with overlays drawn.
    """
    out = real_image.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.4
    thickness = 1

    for result in results:
        if result.status == "not_verifiable":
            continue

        sv = result.part.stencil_value
        color = STATUS_COLORS.get(result.status, (120, 120, 120))

        # Determine where to draw contour
        if result.status in ("present", "uncertain") and result.real_polygon:
            pts = np.array(result.real_polygon, dtype=np.int32).reshape((-1, 1, 2))
            cv2.drawContours(out, [pts], contourIdx=-1, color=color, thickness=2)
            cx = int(np.mean([p[0] for p in result.real_polygon]))
            cy = int(np.mean([p[1] for p in result.real_polygon]))
        elif sv in projected:
            proj = projected[sv]
            # Compute contour from projected mask
            if proj.real_mask is not None:
                mask_u8 = proj.real_mask.astype(np.uint8) * 255
                contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if contours:
                    largest = max(contours, key=cv2.contourArea)
                    if result.status == "missing":
                        _draw_dashed_contour(out, largest, color, thickness=2)
                    else:
                        cv2.drawContours(out, [largest], contourIdx=-1, color=color, thickness=2)
            cx = int(proj.real_centroid[0])
            cy = int(proj.real_centroid[1])
        else:
            continue

        # Text label at centroid
        label = format_part_label(result.part)
        cv2.putText(
            out,
            label,
            (cx + 4, cy),
            font,
            font_scale,
            color,
            thickness,
            cv2.LINE_AA,
        )

    return out


def alignment_overlay(
    render: np.ndarray,
    real_image: np.ndarray,
    H: np.ndarray,
) -> np.ndarray:
    """Warp and blend the CAD render onto the real photo at 50% alpha.

    Args:
        render: (H_cad, W_cad, 3) uint8 RGB CAD render.
        real_image: (H_real, W_real, 3) uint8 RGB real photo.
        H: (3, 3) float64 homography mapping CAD pixels to real pixels.

    Returns:
        (H_real, W_real, 3) uint8 RGB blended image.
    """
    h_real, w_real = real_image.shape[:2]
    warped = cv2.warpPerspective(render, H, (w_real, h_real), flags=cv2.INTER_LINEAR)
    return cv2.addWeighted(warped, 0.5, real_image, 0.5, 0)
