"""GPU memory management utilities (stub).

Implemented in Phase 2.
"""


def get_device(requested: str = "auto") -> str:
    """Return 'cuda' or 'cpu' based on requested device and availability."""
    raise NotImplementedError("GPU utilities not implemented until Phase 2")


def release_model(model) -> None:
    """Release a model from GPU memory and empty the cache."""
    raise NotImplementedError("GPU utilities not implemented until Phase 2")


def oom_retry(fn, *args, **kwargs):
    """Call fn with OOM retry logic (batch halving, CPU fallback)."""
    raise NotImplementedError("GPU utilities not implemented until Phase 2")
