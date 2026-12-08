"""Build human-readable reason strings for part verification results.

Reasons are constructed from signal values and status only — no part names are
referenced. All format strings use numeric placeholders.
"""

from __future__ import annotations

from cadsight.schemas import Signals


def build_reason(
    status: str,
    signals: Signals,
    alignment_confidence: float,
) -> str:
    """Compose a reason string from the given status, signals, and alignment confidence.

    Args:
        status: One of 'present', 'missing', 'uncertain', 'not_verifiable'.
        signals: Extracted signal values (any may be None).
        alignment_confidence: Alignment IoU in [0, 1].

    Returns:
        A plain-text reason string describing why the status was assigned.
    """
    if status == "not_verifiable":
        return "Not Verifiable: part has no visible pixels in the CAD view from this angle."

    if status == "present":
        if signals.sibling is not None and signals.shape is not None:
            return (
                f"Present: strong sibling match ({signals.sibling:.2f}) "
                f"and shape agreement ({signals.shape:.2f})."
            )
        if signals.shape is not None:
            return f"Present: shape score ({signals.shape:.2f}) above present threshold."
        return "Present: weighted signal score above present threshold."

    if status == "missing":
        if signals.sibling is not None and signals.cad is not None:
            return (
                f"Missing: region matches support surface ({signals.cad:.2f}) "
                f"more than siblings ({signals.sibling:.2f}); no detection above threshold."
            )
        if signals.shape is not None:
            return f"Missing: shape score ({signals.shape:.2f}) below missing threshold."
        return "Missing: weighted signal score below missing threshold."

    # uncertain
    parts: list[str] = []
    if signals.shape is not None:
        parts.append(f"shape {signals.shape:.2f}")
    if signals.sibling is not None:
        parts.append(f"sibling {signals.sibling:.2f}")
    if signals.cad is not None:
        parts.append(f"cad {signals.cad:.2f}")
    if signals.detect is not None:
        parts.append(f"detect {signals.detect:.2f}")

    signal_str = ", ".join(parts) if parts else "no signals"
    return (
        f"Uncertain: signals conflict ({signal_str}); "
        f"alignment confidence moderate ({alignment_confidence:.2f})."
    )
