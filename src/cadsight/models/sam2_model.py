"""SAM 2 image predictor and automatic mask generator wrapper.

Wraps SAM2ImagePredictor (point and box prompts) and SAM2AutomaticMaskGenerator
(AMG) from the sam2 package. All inference runs under torch.inference_mode().
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from cadsight.errors import ModelLoadError

if TYPE_CHECKING:
    from sam2.modeling.sam2_base import SAM2Base
    from sam2.sam2_image_predictor import SAM2ImagePredictor

logger = logging.getLogger(__name__)

_WEIGHTS_DIR = Path(__file__).parent.parent.parent.parent / "weights"


def _resolve_sam2_config(model_name: str) -> str:
    """Return the config file name for a sam2.1 model variant.

    Args:
        model_name: Model variant name, e.g. 'sam2.1_hiera_small'.

    Returns:
        Config file name string passed to build_sam2 (e.g. 'sam2.1/sam2.1_hiera_s.yaml').

    Raises:
        ModelLoadError: If model_name is not a recognised variant.
    """
    _CONFIG_MAP = {
        "sam2.1_hiera_tiny": "configs/sam2.1/sam2.1_hiera_t.yaml",
        "sam2.1_hiera_small": "configs/sam2.1/sam2.1_hiera_s.yaml",
        "sam2.1_hiera_base_plus": "configs/sam2.1/sam2.1_hiera_b+.yaml",
        "sam2.1_hiera_large": "configs/sam2.1/sam2.1_hiera_l.yaml",
        "sam2_hiera_tiny": "configs/sam2/sam2_hiera_t.yaml",
        "sam2_hiera_small": "configs/sam2/sam2_hiera_s.yaml",
        "sam2_hiera_base_plus": "configs/sam2/sam2_hiera_b+.yaml",
        "sam2_hiera_large": "configs/sam2/sam2_hiera_l.yaml",
    }
    if model_name not in _CONFIG_MAP:
        raise ModelLoadError(
            f"Unknown SAM2 model variant '{model_name}'. Valid options: {sorted(_CONFIG_MAP)}."
        )
    return _CONFIG_MAP[model_name]


class Sam2Model:
    """SAM 2 wrapper for box-prompted, point-prompted, and automatic mask generation.

    Loaded via Sam2Model.load(). All inference runs under torch.inference_mode().
    """

    def __init__(
        self,
        predictor: SAM2ImagePredictor,
        sam_model: SAM2Base,
        device: str,
        dtype: torch.dtype,
    ) -> None:
        self._predictor = predictor
        self._sam_model = sam_model
        self._device = device
        self._dtype = dtype

    @classmethod
    def load(cls, device: str, dtype: torch.dtype) -> Sam2Model:
        """Load SAM 2 from local weights and return a Sam2Model.

        Args:
            device: 'cuda' or 'cpu'.
            dtype: torch.float16 or torch.float32.

        Returns:
            Loaded Sam2Model instance.

        Raises:
            ModelLoadError: If the checkpoint file does not exist.
        """
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        from cadsight.config import get_config

        cfg = get_config()
        model_name = cfg.models.sam2
        checkpoint = _WEIGHTS_DIR / f"{model_name}.pt"

        if not checkpoint.exists():
            raise ModelLoadError(
                f"SAM2 checkpoint not found: {checkpoint}. "
                "Run scripts/download_weights.py to download model weights."
            )

        config_name = _resolve_sam2_config(model_name)

        with torch.inference_mode():
            sam_model: Any = build_sam2(
                config_file=config_name,
                ckpt_path=str(checkpoint),
                device=device,
                mode="eval",
            )

        if dtype == torch.float16 and device == "cuda":
            # SAM2 uses autocast internally; do not hard-cast the full model,
            # as the transforms always produce float32 inputs.
            pass

        predictor = SAM2ImagePredictor(sam_model)
        logger.info("Loaded SAM2 model '%s' on %s.", model_name, device)
        return cls(predictor=predictor, sam_model=sam_model, device=device, dtype=dtype)

    def predict_box(
        self,
        image_rgb: np.ndarray,
        box_xyxy: tuple[float, float, float, float],
    ) -> np.ndarray:
        """Segment the region described by box_xyxy.

        Args:
            image_rgb: uint8 RGB image (H, W, 3).
            box_xyxy: Bounding box as (x1, y1, x2, y2) in pixel coordinates.

        Returns:
            Boolean mask of shape (H, W).
        """
        with torch.inference_mode():
            self._predictor.set_image(image_rgb)
            box = np.array(box_xyxy, dtype=np.float32)
            masks, scores, _ = self._predictor.predict(
                box=box,
                multimask_output=True,
            )
        best_idx = int(np.argmax(scores))
        return masks[best_idx].astype(bool)

    def predict_point(
        self,
        image_rgb: np.ndarray,
        point_xy: tuple[float, float],
        label: int = 1,
    ) -> np.ndarray:
        """Segment the region around a single point prompt.

        Args:
            image_rgb: uint8 RGB image (H, W, 3).
            point_xy: Point as (x, y) in pixel coordinates.
            label: 1 for foreground, 0 for background.

        Returns:
            Boolean mask of shape (H, W).
        """
        with torch.inference_mode():
            self._predictor.set_image(image_rgb)
            coords = np.array([point_xy], dtype=np.float32)
            labels = np.array([label], dtype=np.int32)
            masks, scores, _ = self._predictor.predict(
                point_coords=coords,
                point_labels=labels,
                multimask_output=True,
            )
        best_idx = int(np.argmax(scores))
        return masks[best_idx].astype(bool)

    def predict_amg(
        self,
        image_rgb: np.ndarray,
        region_mask: np.ndarray | None = None,
    ) -> list[np.ndarray]:
        """Run SAM 2 automatic mask generation (AMG).

        Only call when amg.use_amg is true in config. Points per side is read
        from config.

        Args:
            image_rgb: uint8 RGB image (H, W, 3).
            region_mask: Optional boolean (H, W) mask; returned masks are
                filtered so each overlaps at least 50% with this region.

        Returns:
            List of boolean (H, W) masks.
        """
        from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator

        from cadsight.config import get_config

        cfg = get_config()
        if not cfg.amg.use_amg:
            logger.warning(
                "predict_amg called but amg.use_amg is false in config. Returning empty list."
            )
            return []

        points_per_side = cfg.amg.points_per_side

        with torch.inference_mode():
            amg = SAM2AutomaticMaskGenerator(
                model=self._sam_model,
                points_per_side=points_per_side,
                output_mode="binary_mask",
            )
            annotations = amg.generate(image_rgb)

        masks = [ann["segmentation"].astype(bool) for ann in annotations]

        if region_mask is not None:
            region_area = region_mask.sum()
            filtered: list[np.ndarray] = []
            for m in masks:
                overlap = np.logical_and(m, region_mask).sum()
                if region_area > 0 and overlap / region_area >= 0.5:
                    filtered.append(m)
            return filtered

        return masks
