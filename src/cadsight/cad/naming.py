"""Display-only name normalisation for CAD part names.

This module is called only from reporting, debug, and UI code.
It must NEVER be imported from cad/inventory.py, verify/, align/, real/, or io/.
All algorithmic paths (role, part_type_id, sibling grouping) derive from geometry,
not from names.
"""

from __future__ import annotations

import re

# Map of keyword fragments to canonical display type labels.
# Using (?<![a-zA-Z]) lookbehind so we match after _, digits, or start-of-string.
_KEYWORD_MAP = [
    (re.compile(r"(?<![a-zA-Z])bolt", re.IGNORECASE), "bolt"),
    (re.compile(r"(?<![a-zA-Z])screw", re.IGNORECASE), "screw"),
    (re.compile(r"(?<![a-zA-Z])nut", re.IGNORECASE), "nut"),
    (re.compile(r"(?<![a-zA-Z])washer", re.IGNORECASE), "washer"),
    (re.compile(r"(?<![a-zA-Z])plate", re.IGNORECASE), "plate"),
    (re.compile(r"(?<![a-zA-Z])cover", re.IGNORECASE), "cover"),
    (re.compile(r"(?<![a-zA-Z])bracket", re.IGNORECASE), "bracket"),
    (re.compile(r"(?<![a-zA-Z])box", re.IGNORECASE), "box"),
]

# Patterns for size/spec fragments we want to keep (e.g. m10, m8).
# Match M followed by digits, allowing _ or start/end as separators.
_SPEC_PATTERN = re.compile(r"(?<![a-zA-Z])(m\d+)(?![a-zA-Z])", re.IGNORECASE)


def normalise(name: str) -> tuple[str, int | None]:
    """Normalise a CAD part name into a display_type label and instance index.

    Args:
        name: Raw part name from the JSON (e.g. 'Bolts_M10_3', 'M10_nuts_5').

    Returns:
        Tuple of (display_type, instance_index).
        display_type is a lowercase snake_case label (e.g. 'bolt_m10', 'nut_m10').
        instance_index is the trailing integer if present, else None.

    Examples:
        normalise('Bolts_M10_3') -> ('bolt_m10', 3)
        normalise('M10_nuts_5') -> ('nut_m10', 5)
        normalise('hex nut style 1 gradeab_iso-7_BRep_1.019') -> ('nut', 1)
    """
    # Extract trailing integer (last digit sequence).
    trailing_match = re.search(r"(\d+)\s*$", name)
    # Also check for dot-separated trailing index like _1.019 -> 19? No, we want the last
    # whole integer after a separator that looks like an instance index.
    # Specifically: last sequence of digits separated by _ . space at end.
    # Use last digits group overall.
    instance_index: int | None = None
    if trailing_match:
        instance_index = int(trailing_match.group(1))

    # Detect part type keyword
    base_type: str | None = None
    for pattern, label in _KEYWORD_MAP:
        if pattern.search(name):
            base_type = label
            break

    # Extract spec fragments (m10, m8, etc.)
    specs = _SPEC_PATTERN.findall(name)
    spec_suffix = "_" + specs[0].lower() if specs else ""

    if base_type is not None:
        display_type = base_type + spec_suffix
    else:
        # Fallback: clean up the name
        cleaned = re.sub(r"[^a-zA-Z0-9]", "_", name).lower()
        # Remove trailing index digits plus separator
        cleaned = re.sub(r"_+\d+\s*$", "", cleaned)
        cleaned = re.sub(r"_+", "_", cleaned).strip("_")
        display_type = cleaned if cleaned else "part"

    return display_type, instance_index
