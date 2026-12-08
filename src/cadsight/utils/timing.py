"""Stage timing utilities with CUDA synchronisation (stub).

Implemented in Phase 2.
"""

from contextlib import contextmanager


@contextmanager
def stage_timer(name: str):
    """Context manager that records elapsed time for a named stage."""
    raise NotImplementedError("Timing utilities not implemented until Phase 2")


def get_timings() -> dict[str, float]:
    """Return accumulated stage timings in milliseconds."""
    raise NotImplementedError("Timing utilities not implemented until Phase 2")
