"""Model registry: lazy loading, caching, and release of all inference models.

One singleton instance is created at module level. All code must obtain models
through get_registry().get(name) and must never load model weights directly.
"""

from __future__ import annotations

import logging
from typing import Any

import torch

from cadsight.config import get_config
from cadsight.errors import ModelLoadError

logger = logging.getLogger(__name__)

_KNOWN_MODELS = frozenset({"sam2", "dinov2", "owlv2", "matcher"})


class ModelRegistry:
    """Lazy-loading, single-instance cache for all inference models.

    Models are loaded on first access in fp16 on CUDA or fp32 on CPU,
    depending on the configured device. All inference must run under
    torch.inference_mode(); this is enforced inside each model wrapper.

    Only one global instance (_registry) is created at module level.
    """

    def __init__(self) -> None:
        self._cache: dict[str, Any] = {}
        self._device_override: str | None = None

    # ------------------------------------------------------------------
    # Device helpers
    # ------------------------------------------------------------------

    def set_device(self, device: str | None) -> None:
        """Override the target device ('cuda', 'cpu', or None for config default).

        If the resolved device changes while models are cached, clears the cache
        so subsequent gets reload on the requested device.
        """
        old_device = self.device
        self._device_override = device if device not in (None, "auto") else None
        if self._cache and self.device != old_device:
            self.release_all()

    @property
    def device(self) -> str:
        """Return the resolved device string ('cuda' or 'cpu')."""
        if self._device_override is not None:
            return self._device_override
        cfg = get_config()
        requested = cfg.device
        if requested == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return requested

    @property
    def dtype(self) -> torch.dtype:
        """Return the dtype to use: fp16 on CUDA, fp32 on CPU."""
        return torch.float16 if self.device == "cuda" else torch.float32

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get(self, name: str) -> Any:
        """Return the model for name, loading it on first call.

        Args:
            name: One of 'sam2', 'dinov2', 'owlv2', 'matcher'.

        Returns:
            The loaded model wrapper instance.

        Raises:
            ModelLoadError: If name is unknown or the model cannot be loaded.
        """
        if name not in _KNOWN_MODELS:
            raise ModelLoadError(f"Unknown model '{name}'. Valid names: {sorted(_KNOWN_MODELS)}.")
        if name not in self._cache:
            self._cache[name] = self._load(name)
        return self._cache[name]

    def release(self, name: str) -> None:
        """Unload the named model and free its GPU memory.

        Args:
            name: Model name to release. No-op if not currently loaded.
        """
        if name in self._cache:
            del self._cache[name]
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            logger.debug("Released model '%s'.", name)

    def release_all(self) -> None:
        """Unload all loaded models and free GPU memory."""
        names = list(self._cache.keys())
        for name in names:
            self.release(name)

    def peak_vram_mb(self) -> float | None:
        """Return peak GPU memory allocated in MB, or None on CPU.

        Returns:
            Peak VRAM in MB since the last reset, or None if CUDA is unavailable.
        """
        if not torch.cuda.is_available():
            return None
        return torch.cuda.max_memory_allocated() / 1e6

    def reset_peak_vram(self) -> None:
        """Reset the peak GPU memory tracking counter."""
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

    # ------------------------------------------------------------------
    # Internal loader
    # ------------------------------------------------------------------

    def _load(self, name: str) -> Any:
        """Load and return a model by name.

        Args:
            name: One of the known model names.

        Returns:
            Loaded model wrapper.

        Raises:
            ModelLoadError: If loading fails.
        """
        device = self.device
        dtype = self.dtype
        logger.info("Loading model '%s' on %s (%s).", name, device, dtype)

        try:
            if name == "sam2":
                from cadsight.models.sam2_model import Sam2Model

                return Sam2Model.load(device=device, dtype=dtype)

            if name == "dinov2":
                from cadsight.models.dinov2_model import Dinov2Model

                return Dinov2Model.load(device=device, dtype=dtype)

            if name == "owlv2":
                from cadsight.models.owlv2_model import Owlv2Model

                return Owlv2Model.load(device=device, dtype=dtype)

            if name == "matcher":
                from cadsight.models.matcher_model import MatcherModel

                return MatcherModel.load(device=device, dtype=dtype)

        except ModelLoadError:
            raise
        except Exception as exc:
            raise ModelLoadError(f"Failed to load model '{name}': {exc}") from exc

        # Should never reach here because of the _KNOWN_MODELS guard above.
        raise ModelLoadError(f"Unhandled model name '{name}'.")


# Single global instance (the only allowed global mutable state).
_registry = ModelRegistry()


def get_registry() -> ModelRegistry:
    """Return the singleton ModelRegistry.

    Returns:
        The module-level ModelRegistry instance.
    """
    return _registry
