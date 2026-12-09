"""GPU memory management utilities.

Provides OOM-resilient inference with batch-halving retry and CPU fallback.
"""

from __future__ import annotations

import logging
from typing import Any

import torch

from cadsight.errors import GpuMemoryError

logger = logging.getLogger(__name__)


def run_with_oom_retry(
    fn: Any,
    *args: Any,
    batch_size: int,
    min_batch: int = 1,
    **kwargs: Any,
) -> Any:
    """Call fn(*args, batch_size=batch_size, **kwargs) with OOM retry logic.

    On CUDA out-of-memory the batch size is halved repeatedly down to min_batch.
    If still OOM at the minimum batch size, all tensor args are moved to CPU
    and the call is retried once. If that also fails, GpuMemoryError is raised.

    Args:
        fn: Callable to invoke.
        *args: Positional arguments forwarded to fn.
        batch_size: Initial batch size passed as keyword argument to fn.
        min_batch: Smallest batch size to try before falling back to CPU.
        **kwargs: Additional keyword arguments forwarded to fn.

    Returns:
        Whatever fn returns.

    Raises:
        GpuMemoryError: If the call fails at min_batch on GPU and also fails on CPU.
    """
    current_batch = batch_size

    while current_batch >= min_batch:
        try:
            return fn(*args, batch_size=current_batch, **kwargs)
        except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
            if not _is_oom(exc):
                raise
            if current_batch <= min_batch:
                break
            current_batch = max(min_batch, current_batch // 2)
            logger.warning("OOM error; retrying with batch_size=%d", current_batch)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # CPU fallback
    logger.warning("OOM at batch_size=%d; falling back to CPU for this call", current_batch)
    cpu_args = tuple(_to_cpu(a) for a in args)
    cpu_kwargs = {k: _to_cpu(v) for k, v in kwargs.items()}
    try:
        return fn(*cpu_args, batch_size=current_batch, **cpu_kwargs)
    except Exception as exc:
        raise GpuMemoryError(
            f"Out of memory even after batch reduction to {current_batch} and CPU fallback."
        ) from exc


def _is_oom(exc: Exception) -> bool:
    """Return True if exc is a CUDA out-of-memory error."""
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


def _to_cpu(value: Any) -> Any:
    """Move a tensor (or leave non-tensor values unchanged) to CPU."""
    if isinstance(value, torch.Tensor):
        return value.cpu()
    return value
