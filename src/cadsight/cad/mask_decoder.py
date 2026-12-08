"""Decode the BMP mask file into a 2D stencil map aligned to the CAD render."""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np

from cadsight.errors import MaskDecodeError
from cadsight.schemas import JsonPart
from cadsight.utils.logging import get_logger

logger = get_logger("cad.mask_decoder")


class DecodeResult(NamedTuple):
    stencil_map: np.ndarray  # shape (H, W), dtype int32
    encoding_name: str


def _channel_match_score(channel: np.ndarray, json_ids: set[int]) -> int:
    """Count how many JSON stencil IDs appear as non-zero values in this channel."""
    unique_nonzero = set(channel[channel > 0].tolist())
    return len(unique_nonzero & json_ids)


def _detect_encoding(raw: np.ndarray, json_ids: set[int]) -> tuple[np.ndarray, str]:
    """Detect the stencil encoding in the raw mask image.

    Args:
        raw: Raw image as read by cv2.IMREAD_UNCHANGED.
        json_ids: Expected stencil values from the JSON.

    Returns:
        Tuple of (stencil_map as int32 2D array, encoding_name string).

    Raises:
        MaskDecodeError: If fewer than 50% of JSON IDs appear in any encoding tried.
    """
    min_required = max(1, len(json_ids) // 2)

    # --- Single channel (grayscale) ------------------------------------------
    if raw.ndim == 2:
        stencil = raw.astype(np.int32)
        found = len(set(stencil[stencil > 0].flat) & json_ids)
        if found >= min_required:
            return stencil, "single_channel"
        raise MaskDecodeError(
            f"Single-channel mask: only {found}/{len(json_ids)} JSON IDs found "
            f"(need >= {min_required})."
        )

    # --- Multi-channel: pick best single channel -----------------------------
    if raw.ndim == 3:
        n_channels = raw.shape[2]
        best_score = -1
        best_idx = -1
        for c in range(n_channels):
            score = _channel_match_score(raw[:, :, c], json_ids)
            if score > best_score:
                best_score = score
                best_idx = c

        if best_score >= min_required:
            stencil = raw[:, :, best_idx].astype(np.int32)
            channel_name = ["B", "G", "R", "A"][best_idx] if best_idx < 4 else str(best_idx)
            return stencil, f"channel_{channel_name}"

        # --- Packed RGB: R + 256*G + 65536*B ---------------------------------
        # cv2 reads BGR, so: B=raw[:,:,0], G=raw[:,:,1], R=raw[:,:,2]
        packed = (
            raw[:, :, 2].astype(np.int64)
            + raw[:, :, 1].astype(np.int64) * 256
            + raw[:, :, 0].astype(np.int64) * 65536
        )
        found_packed = len(set(packed[packed > 0].flat) & json_ids)
        if found_packed >= min_required:
            return packed.astype(np.int32), "packed_rgb"

        raise MaskDecodeError(
            f"Multi-channel mask: best single-channel score {best_score}/{len(json_ids)}, "
            f"packed RGB score {found_packed}/{len(json_ids)}. "
            f"Need >= {min_required} matches."
        )

    raise MaskDecodeError(f"Unexpected mask array dimensionality: {raw.ndim}")


def decode_mask(
    mask_path: Path,
    parts: list[JsonPart],
    render_size: tuple[int, int],  # (height, width)
    aspect_tol: float = 0.02,
) -> DecodeResult:
    """Read and decode the mask BMP, returning a 2D stencil map in render space.

    Args:
        mask_path: Path to the BMP mask file.
        parts: List of JSON parts with expected stencil values.
        render_size: Target size (height, width) to resize the mask to.
        aspect_tol: Maximum allowed aspect ratio difference (default 0.02 = 2%).

    Returns:
        DecodeResult with stencil_map (2D int32) and encoding_name string.

    Raises:
        MaskDecodeError: Encoding undetectable, aspect ratio mismatch, or
                         fewer than 50% of JSON IDs appear.
    """
    raw = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise MaskDecodeError(f"Cannot read mask file: {mask_path}")

    # --- Aspect ratio check --------------------------------------------------
    mask_h, mask_w = raw.shape[:2]
    render_h, render_w = render_size

    mask_ratio = mask_w / mask_h
    render_ratio = render_w / render_h
    if abs(mask_ratio - render_ratio) > aspect_tol:
        raise MaskDecodeError(
            f"Mask aspect ratio {mask_ratio:.4f} differs from render aspect ratio "
            f"{render_ratio:.4f} by more than {aspect_tol:.2%}. "
            f"Mask: {mask_w}x{mask_h}, Render: {render_w}x{render_h}."
        )

    # --- Encoding detection --------------------------------------------------
    json_ids: set[int] = {p.stencil_value for p in parts}
    stencil_raw, encoding_name = _detect_encoding(raw, json_ids)

    # --- Cross-validate IDs --------------------------------------------------
    mask_ids: set[int] = set(stencil_raw[stencil_raw > 0].flat)

    extra_ids = mask_ids - json_ids
    if extra_ids:
        logger.warning(
            "Stencil IDs in mask but not in JSON (treating as unknown): %s",
            sorted(extra_ids),
        )

    missing_ids = json_ids - mask_ids
    if missing_ids:
        logger.info(
            "Stencil IDs in JSON but not in mask (will be not_verifiable): %s",
            sorted(missing_ids),
        )

    # --- Resize to render space with nearest-neighbour -----------------------
    if (mask_h, mask_w) != (render_h, render_w):
        stencil_resized = cv2.resize(
            stencil_raw.astype(np.int32),
            (render_w, render_h),
            interpolation=cv2.INTER_NEAREST,
        )
    else:
        stencil_resized = stencil_raw

    return DecodeResult(stencil_map=stencil_resized.astype(np.int32), encoding_name=encoding_name)
