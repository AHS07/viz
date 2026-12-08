"""Colour palette and label formatting for CADSight visualisation overlays.

Defines per-status RGB colours and a display label formatter. Part names are
used only here (the one permitted display-only location).
"""

from __future__ import annotations

from cadsight.schemas import CadPart

# RGB colours per verification status.
STATUS_COLORS: dict[str, tuple[int, int, int]] = {
    "present": (0, 200, 0),
    "missing": (220, 0, 0),
    "uncertain": (220, 160, 0),
    "not_verifiable": (120, 120, 120),
    "unexpected": (160, 0, 220),
}


def format_part_label(part: CadPart) -> str:
    """Return the display label for a part.

    This is the one place in the pipeline where part.name is used. It is for
    display purposes only and must not be called from any algorithmic module.

    Args:
        part: CadPart whose name is used as the label.

    Returns:
        The raw part name string.
    """
    return part.name
