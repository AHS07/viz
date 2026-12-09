"""DINOv2 ViT-B/14 embedding wrapper.

Loads facebook/dinov2-base via transformers and produces L2-normalised
1536-dim feature vectors (CLS token + mean patch tokens) for image crops.
All inference runs under torch.inference_mode().
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from cadsight.utils.gpu import run_with_oom_retry

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
_CROP_SIZE = 224
_DEFAULT_BATCH = 32


class Dinov2Model:
    """DINOv2 ViT-B/14 wrapper.

    Produces L2-normalised 1536-dim embeddings (CLS + mean-patch concatenation)
    from RGB image crops.
    """

    def __init__(
        self,
        model: Any,
        device: str,
        dtype: torch.dtype,
    ) -> None:
        self._model = model
        self._device = device
        self._dtype = dtype

    @classmethod
    def load(cls, device: str, dtype: torch.dtype) -> Dinov2Model:
        """Load facebook/dinov2-base and return a Dinov2Model.

        Args:
            device: 'cuda' or 'cpu'.
            dtype: torch.float16 or torch.float32.

        Returns:
            Loaded Dinov2Model instance.
        """
        from transformers import AutoModel

        try:
            model = AutoModel.from_pretrained("facebook/dinov2-base", local_files_only=True)
        except OSError:
            model = AutoModel.from_pretrained("facebook/dinov2-base")
        model = model.to(device=device, dtype=dtype)
        model.eval()
        logger.info("Loaded DINOv2 ViT-B on %s (%s).", device, dtype)
        return cls(model=model, device=device, dtype=dtype)

    def embed(
        self,
        crops: list[np.ndarray],
        batch_size: int | None = None,
    ) -> np.ndarray:
        """Embed a list of RGB crops into L2-normalised feature vectors.

        Each crop is resized to 224x224, normalised with ImageNet statistics,
        then forwarded through DINOv2. The output is the concatenation of the
        CLS token and the mean of all patch tokens, L2-normalised, giving a
        1536-dim vector.

        Args:
            crops: List of uint8 RGB images, each shape (H, W, 3).
            batch_size: GPU batch size. Defaults to 32. OOM triggers retry.

        Returns:
            Float32 array of shape (N, 1536).
        """
        if not crops:
            return np.empty((0, 1536), dtype=np.float32)

        effective_batch = batch_size if batch_size is not None else _DEFAULT_BATCH
        tensors = self._preprocess(crops)

        return run_with_oom_retry(
            self._forward_batch,
            tensors,
            batch_size=effective_batch,
        )

    def _preprocess(self, crops: list[np.ndarray]) -> np.ndarray:
        """Resize and normalise crops to (N, 3, 224, 224) float32 array.

        Args:
            crops: List of uint8 RGB images.

        Returns:
            Float32 array of shape (N, 3, 224, 224).
        """
        import cv2

        processed: list[np.ndarray] = []
        for crop in crops:
            resized = cv2.resize(crop, (_CROP_SIZE, _CROP_SIZE), interpolation=cv2.INTER_LINEAR)
            img = resized.astype(np.float32) / 255.0
            img = (img - _IMAGENET_MEAN) / _IMAGENET_STD
            img = img.transpose(2, 0, 1)  # HWC -> CHW
            processed.append(img)
        return np.stack(processed, axis=0)  # (N, 3, 224, 224)

    def _forward_batch(
        self,
        tensors: np.ndarray,
        batch_size: int,
    ) -> np.ndarray:
        """Run DINOv2 forward pass in batches and return embeddings.

        Args:
            tensors: Float32 array of shape (N, 3, 224, 224).
            batch_size: Number of images per GPU batch.

        Returns:
            Float32 array of shape (N, 1536).
        """
        n = tensors.shape[0]
        embeddings: list[np.ndarray] = []

        with torch.inference_mode():
            for start in range(0, n, batch_size):
                chunk = tensors[start : start + batch_size]
                t = torch.from_numpy(chunk).to(device=self._device, dtype=self._dtype)
                outputs = self._model(pixel_values=t, output_hidden_states=False)
                last_hidden = outputs.last_hidden_state  # (B, 1 + num_patches, 768)
                cls_token = last_hidden[:, 0, :]  # (B, 768)
                patch_tokens = last_hidden[:, 1:, :]  # (B, num_patches, 768)
                mean_patch = patch_tokens.mean(dim=1)  # (B, 768)
                vec = torch.cat([cls_token, mean_patch], dim=1)  # (B, 1536)
                vec = torch.nn.functional.normalize(vec, p=2, dim=1)
                embeddings.append(vec.float().cpu().numpy())

        return np.concatenate(embeddings, axis=0)
