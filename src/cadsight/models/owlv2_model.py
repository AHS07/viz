"""OWLv2 open-vocabulary object detection wrapper.

Wraps google/owlv2-base-patch16-ensemble from transformers for zero-shot
detection with text prompts. All inference runs under torch.inference_mode().
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)


class Owlv2Model:
    """OWLv2 open-vocabulary detector wrapper.

    Loads google/owlv2-base-patch16-ensemble and runs inference with caller-
    supplied text prompts. Use prompts from config (detect.prompts) only;
    never derive prompts from part names.
    """

    def __init__(
        self,
        processor: Any,
        model: Any,
        device: str,
        dtype: torch.dtype,
    ) -> None:
        self._processor = processor
        self._model = model
        self._device = device
        self._dtype = dtype

    @classmethod
    def load(cls, device: str, dtype: torch.dtype) -> Owlv2Model:
        """Load google/owlv2-base-patch16-ensemble and return an Owlv2Model.

        Args:
            device: 'cuda' or 'cpu'.
            dtype: torch.float16 or torch.float32.

        Returns:
            Loaded Owlv2Model instance.
        """
        from transformers import Owlv2ForObjectDetection, Owlv2Processor

        try:
            processor = Owlv2Processor.from_pretrained(
                "google/owlv2-base-patch16-ensemble", local_files_only=True
            )
            model = Owlv2ForObjectDetection.from_pretrained(
                "google/owlv2-base-patch16-ensemble", local_files_only=True
            )
        except OSError:
            processor = Owlv2Processor.from_pretrained("google/owlv2-base-patch16-ensemble")
            model = Owlv2ForObjectDetection.from_pretrained("google/owlv2-base-patch16-ensemble")
        model = model.to(device=device, dtype=dtype)
        model.eval()
        logger.info("Loaded OWLv2 on %s (%s).", device, dtype)
        return cls(processor=processor, model=model, device=device, dtype=dtype)

    def detect(
        self,
        image_rgb: np.ndarray,
        texts: list[str],
        score_threshold: float = 0.05,
    ) -> list[dict]:
        """Run open-vocabulary detection on image_rgb with text prompts.

        Args:
            image_rgb: uint8 RGB image (H, W, 3).
            texts: List of text prompts. Must come from config (detect.prompts
                or localiser.prompts), never from part names.
            score_threshold: Minimum confidence score to include a detection.

        Returns:
            List of dicts, each with keys:
                'box_xyxy': [x1, y1, x2, y2] in absolute pixel coordinates,
                'score': float,
                'label': str (the matched text prompt).
        """
        from PIL import Image as PILImage

        h, w = image_rgb.shape[:2]
        pil_image = PILImage.fromarray(image_rgb)

        inputs = self._processor(
            text=[texts],
            images=pil_image,
            return_tensors="pt",
        )
        inputs = {k: v.to(device=self._device) for k, v in inputs.items()}

        with torch.inference_mode():
            outputs = self._model(**inputs)

        # Post-process to absolute pixel coordinates.
        target_sizes = torch.tensor([[h, w]], device=self._device)
        results = self._processor.post_process_grounded_object_detection(
            outputs=outputs,
            threshold=score_threshold,
            target_sizes=target_sizes,
            text_labels=[texts],
        )

        detections: list[dict] = []
        result = results[0]
        text_label_list: list[str] = result.get("text_labels") or []
        for i, (box, score) in enumerate(zip(result["boxes"], result["scores"], strict=False)):
            box_list = box.cpu().tolist()
            x1, y1, x2, y2 = box_list
            label = text_label_list[i] if i < len(text_label_list) else ""
            detections.append(
                {
                    "box_xyxy": [x1, y1, x2, y2],
                    "score": float(score),
                    "label": label,
                }
            )

        return detections
