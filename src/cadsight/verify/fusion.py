"""Fuse per-part signals into a final status, score, and reason string.

The fusion gate checks weighted score, a disagreement gate (top-2 by weight),
and an alignment confidence gate. No part names are referenced.
"""

from __future__ import annotations

from cadsight.config import Config
from cadsight.schemas import Signals
from cadsight.verify import reasons as _reasons


def fuse(
    signals: Signals,
    alignment_confidence: float,
    config: Config,
) -> tuple[str, float, str]:
    """Fuse signals into (status, score, reason).

    Fusion steps:
    1. Collect non-None signals with their configured weights.
    2. Compute weighted average score.
    3. Apply threshold gates: present / missing / uncertain.
    4. Apply disagreement gate: if the top-2 signals by weight disagree by
       more than config.fusion.max_signal_gap, force 'uncertain'.
    5. Apply alignment gate: if alignment_confidence is low and status is
       'missing', force 'uncertain'.

    Args:
        signals: Extracted Signals object (any field may be None).
        alignment_confidence: Alignment IoU in [0, 1].
        config: Loaded Config with fusion weights and thresholds.

    Returns:
        Tuple of (status, score, reason_string).
    """
    w = config.fusion.weights

    # Collect available (name, weight, value) tuples
    candidates = [
        ("sibling", w.sibling, signals.sibling),
        ("shape", w.shape, signals.shape),
        ("detect", w.detect, signals.detect),
        ("cad", w.cad, signals.cad),
    ]
    available = [(name, weight, value) for name, weight, value in candidates if value is not None]

    if not available:
        reason = _reasons.build_reason("not_verifiable", signals, alignment_confidence)
        return ("not_verifiable", 0.0, reason)

    total_weight = sum(weight for _, weight, _ in available)
    score = sum(weight * value for _, weight, value in available) / total_weight

    # Base status from thresholds
    if score >= config.fusion.present_threshold:
        status = "present"
    elif score <= config.fusion.missing_threshold:
        status = "missing"
    else:
        status = "uncertain"

    # Disagreement gate: sort by weight descending; check top-2 value gap.
    # Only fires when the signals genuinely contradict — one above present_threshold
    # AND one below missing_threshold. A large gap where both signals point in the
    # same direction (e.g. shape=0.90, detect=0.15 both pointing "maybe missing")
    # should not force Uncertain because there is no actual contradiction.
    # Also never fires when the base status is already 'missing' — conflicting
    # signals on a low-score part should stay missing, not be promoted to uncertain.
    if status != "missing" and len(available) >= 2:
        sorted_by_weight = sorted(available, key=lambda x: x[1], reverse=True)
        top_value = sorted_by_weight[0][2]
        second_value = sorted_by_weight[1][2]
        genuine_contradiction = (
            top_value > config.fusion.present_threshold
            and second_value < config.fusion.missing_threshold
        ) or (
            top_value < config.fusion.missing_threshold
            and second_value > config.fusion.present_threshold
        )
        if genuine_contradiction:
            status = "uncertain"

    # Physical absence gate: if shape AND cad both strongly indicate absence
    # (very poor geometric fit + poor embedding match), override sibling signal.
    # Handles the nested-part trap where a sibling visually overlaps the
    # projected centroid (e.g., washer present at a missing bolt's location).
    if (
        status in ("present", "uncertain")
        and signals.shape is not None
        and signals.shape < config.fusion.low_shape_gate
        and signals.cad is not None
        and signals.cad < config.fusion.low_cad_gate
    ):
        status = "missing"

    # CAD-shape conflict gate: SAM2 found a large region but DINOv2 says it
    # doesn't look like the CAD part: likely a surface feature, not the part.
    # Only fires when sibling signal is absent or indicates absence (<= 0.20),
    # so a strong sibling agreement prevents a false trigger.
    sibling_val = signals.sibling if signals.sibling is not None else 0.0
    if (
        status in ("present", "uncertain")
        and sibling_val <= 0.20
        and signals.shape is not None
        and signals.shape > 0.6
        and signals.cad is not None
        and signals.cad < config.fusion.high_shape_low_cad_threshold
    ):
        status = "missing"

    # Alignment gate: low-confidence missing -> uncertain
    if status == "missing" and alignment_confidence < config.fusion.min_alignment_conf:
        status = "uncertain"

    reason = _reasons.build_reason(status, signals, alignment_confidence)
    return (status, score, reason)
