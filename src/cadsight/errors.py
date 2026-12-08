"""Custom exceptions for CADSight.

All errors inherit from CadSightError. Raise specific subclasses with
plain, actionable messages.
"""


class CadSightError(Exception):
    """Base exception for all CADSight errors."""


class InputError(CadSightError):
    """Missing, unreadable or duplicate input files."""


class MaskResolutionError(CadSightError):
    """Mask file cannot be matched to the JSON key unambiguously."""


class MaskDecodeError(CadSightError):
    """Mask encoding cannot be detected, IDs do not match JSON, or aspect ratio mismatch."""


class AlignmentError(CadSightError):
    """Assembly not found or alignment confidence below minimum."""


class ModelLoadError(CadSightError):
    """Model weights missing or failed to load."""


class GpuMemoryError(CadSightError):
    """Out of memory even after batch reduction and CPU fallback."""
