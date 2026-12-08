"""Project-wide logging setup for CADSight.

Provides a 'cadsight' root logger with a RichHandler. Call get_logger()
to get a child logger; the handler is attached once at import time.
"""

from __future__ import annotations

import logging

from rich.logging import RichHandler

_LOGGER_NAME = "cadsight"
_configured = False


def _configure_root() -> None:
    global _configured
    if _configured:
        return
    root = logging.getLogger(_LOGGER_NAME)
    if root.handlers:
        _configured = True
        return
    handler = RichHandler(show_path=False, rich_tracebacks=True)
    handler.setLevel(logging.DEBUG)
    root.addHandler(handler)
    root.setLevel(logging.INFO)
    root.propagate = False
    _configured = True


_configure_root()


def get_logger(name: str) -> logging.Logger:
    """Return a child logger under the 'cadsight' namespace.

    Args:
        name: Sub-name, e.g. 'io.loader' or 'cad.inventory'.

    Returns:
        logging.Logger named 'cadsight.<name>'.
    """
    _configure_root()
    return logging.getLogger(f"{_LOGGER_NAME}.{name}")
