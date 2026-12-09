"""SuperPoint + LightGlue feature matcher wrapper.

Wraps the lightglue package (SuperPoint extractor and LightGlue matcher) for
keypoint extraction and matching between two grayscale images.
All inference runs under torch.inference_mode().
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import torch

logger = logging.getLogger(__name__)


class MatcherModel:
    """SuperPoint + LightGlue feature matcher.

    Extracts keypoints with SuperPoint and matches them with LightGlue.
    """

    def __init__(
        self,
        extractor: Any,
        matcher: Any,
        device: str,
        dtype: torch.dtype,
    ) -> None:
        self._extractor = extractor
        self._matcher = matcher
        self._device = device
        self._dtype = dtype

    @classmethod
    def load(cls, device: str, dtype: torch.dtype) -> MatcherModel:
        """Load SuperPoint and LightGlue and return a MatcherModel.

        Args:
            device: 'cuda' or 'cpu'.
            dtype: torch.float16 or torch.float32.

        Returns:
            Loaded MatcherModel instance.
        """
        from lightglue import LightGlue, SuperPoint

        extractor = SuperPoint(max_num_keypoints=2048).eval().to(device)
        matcher = LightGlue(features="superpoint").eval().to(device)
        logger.info("Loaded SuperPoint + LightGlue on %s.", device)
        return cls(extractor=extractor, matcher=matcher, device=device, dtype=dtype)

    def match(
        self,
        image0_gray: np.ndarray,
        image1_gray: np.ndarray,
        mask0: np.ndarray | None = None,
        mask1: np.ndarray | None = None,
    ) -> dict:
        """Extract and match keypoints between two grayscale images.

        Keypoints outside the provided masks are removed before returning.

        Args:
            image0_gray: uint8 grayscale image (H, W).
            image1_gray: uint8 grayscale image (H, W).
            mask0: Optional boolean (H, W) mask for image0; only keypoints
                inside this mask are kept.
            mask1: Optional boolean (H, W) mask for image1; only keypoints
                inside this mask are kept.

        Returns:
            Dict with keys:
                'keypoints0': np.ndarray (N, 2) float,
                'keypoints1': np.ndarray (M, 2) float,
                'matches': np.ndarray (K, 2) int - indices into kp0 and kp1,
                'scores': np.ndarray (K,) float.
        """
        from lightglue.utils import numpy_image_to_torch

        t0 = numpy_image_to_torch(image0_gray).to(self._device)
        t1 = numpy_image_to_torch(image1_gray).to(self._device)

        with torch.inference_mode():
            feats0 = self._extractor.extract(t0)
            feats1 = self._extractor.extract(t1)
            matches_data = self._matcher({"image0": feats0, "image1": feats1})

        # Remove batch dim (shape B x N x 2 -> N x 2).
        kp0 = feats0["keypoints"][0].cpu().numpy()  # (N, 2)
        kp1 = feats1["keypoints"][0].cpu().numpy()  # (M, 2)

        # LightGlue returns matches as a list of (K, 2) tensors per batch item.
        raw_matches = matches_data["matches"]
        m = raw_matches[0]
        match_arr = m.cpu().numpy()  # (K, 2)

        raw_scores = matches_data["scores"]
        s = raw_scores[0]
        score_arr = s.cpu().numpy()  # (K,)

        # Apply mask filtering if provided.
        if mask0 is not None or mask1 is not None:
            kp0, kp1, match_arr, score_arr = self._filter_masks(
                kp0, kp1, match_arr, score_arr, mask0, mask1
            )

        return {
            "keypoints0": kp0,
            "keypoints1": kp1,
            "matches": match_arr,
            "scores": score_arr,
        }

    def _filter_masks(
        self,
        kp0: np.ndarray,
        kp1: np.ndarray,
        matches: np.ndarray,
        scores: np.ndarray,
        mask0: np.ndarray | None,
        mask1: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Filter matches so both endpoints lie within their respective masks.

        Args:
            kp0: Keypoints from image0, shape (N, 2).
            kp1: Keypoints from image1, shape (M, 2).
            matches: Match index pairs, shape (K, 2).
            scores: Match scores, shape (K,).
            mask0: Boolean mask for image0 or None.
            mask1: Boolean mask for image1 or None.

        Returns:
            Filtered (kp0, kp1, matches, scores). kp0 and kp1 are unchanged;
            only matches and scores are filtered.
        """
        if matches.shape[0] == 0:
            return kp0, kp1, matches, scores

        keep = np.ones(matches.shape[0], dtype=bool)

        if mask0 is not None:
            h0, w0 = mask0.shape
            for i, (idx0, _) in enumerate(matches):
                x, y = int(round(kp0[idx0, 0])), int(round(kp0[idx0, 1]))
                x = max(0, min(w0 - 1, x))
                y = max(0, min(h0 - 1, y))
                if not mask0[y, x]:
                    keep[i] = False

        if mask1 is not None:
            h1, w1 = mask1.shape
            for i, (_, idx1) in enumerate(matches):
                if not keep[i]:
                    continue
                x, y = int(round(kp1[idx1, 0])), int(round(kp1[idx1, 1]))
                x = max(0, min(w1 - 1, x))
                y = max(0, min(h1 - 1, y))
                if not mask1[y, x]:
                    keep[i] = False

        return kp0, kp1, matches[keep], scores[keep]
