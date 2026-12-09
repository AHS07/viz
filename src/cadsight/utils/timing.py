"""Stage timing utilities with CUDA synchronisation.

Provides StageTimer, a context manager that records wall-clock elapsed time
per pipeline stage, calling torch.cuda.synchronize() on exit when CUDA is
available to ensure GPU work is complete before reading the clock.
"""

from __future__ import annotations

import time
from types import TracebackType


class StageTimer:
    """Context manager that records wall-clock elapsed time for a named stage.

    Times are stored in milliseconds in the provided dict, keyed by the stage
    name. If CUDA is available, torch.cuda.synchronize() is called on exit
    before the clock is read.

    Usage::

        timings: dict[str, float] = {}
        with StageTimer(timings, "stage_name"):
            ...
        print(timings["stage_name"])  # elapsed ms

    Args:
        timings: Dict modified in-place with the recorded elapsed time.
        stage: Key under which the elapsed time (ms) is stored.
    """

    def __init__(self, timings: dict[str, float], stage: str) -> None:
        self._timings = timings
        self._stage = stage
        self._start: float = 0.0

    def __enter__(self) -> StageTimer:
        self._start = time.perf_counter()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - self._start) * 1000.0
        self._timings[self._stage] = elapsed_ms
