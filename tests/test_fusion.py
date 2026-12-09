"""Unit tests for verify/fusion.py.

All tests are CPU-only (no GPU required). A minimal Config is built from the
default YAML so that threshold values match what production code uses.
"""

from __future__ import annotations

from pathlib import Path

from cadsight.schemas import Signals  # noqa: I001
from cadsight.verify.fusion import fuse

# ---------------------------------------------------------------------------
# Minimal config fixture
# ---------------------------------------------------------------------------


def _make_config():
    """Return a Config loaded from the default YAML."""
    from cadsight.config import load_config

    return load_config()


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_weighted_average_all_four_signals():
    """Weighted average is computed correctly with all 4 signals available."""
    config = _make_config()
    # weights: sibling=0.40, shape=0.25, detect=0.20, cad=0.15
    signals = Signals(sibling=0.80, shape=0.80, detect=0.80, cad=0.80)
    status, score, reason = fuse(signals, alignment_confidence=0.90, config=config)
    # All signals equal -> weighted avg == 0.80
    assert abs(score - 0.80) < 1e-6
    assert status == "present"
    assert reason


def test_weighted_average_two_signals():
    """Weighted average is correct when only 2 signals are available."""
    config = _make_config()
    # Only sibling (0.40) and shape (0.25) available
    # expected score = (0.40*0.70 + 0.25*0.70) / (0.40 + 0.25) = 0.70
    signals = Signals(sibling=0.70, shape=0.70, detect=None, cad=None)
    status, score, reason = fuse(signals, alignment_confidence=0.90, config=config)
    assert abs(score - 0.70) < 1e-6
    assert status == "present"


def test_threshold_boundaries():
    """Scores at threshold boundaries map to correct statuses."""
    config = _make_config()
    # present_threshold = 0.58, missing_threshold = 0.45

    # score = 0.58 -> present
    s_present = Signals(shape=0.58)
    st, sc, _ = fuse(s_present, alignment_confidence=0.90, config=config)
    assert st == "present", f"Expected present, got {st}"

    # score = 0.35 -> missing (below missing_threshold=0.45)
    s_missing = Signals(shape=0.35)
    st, sc, _ = fuse(s_missing, alignment_confidence=0.90, config=config)
    assert st == "missing", f"Expected missing, got {st}"

    # score = 0.52 -> uncertain (between thresholds)
    s_uncertain = Signals(shape=0.52)
    st, sc, _ = fuse(s_uncertain, alignment_confidence=0.90, config=config)
    assert st == "uncertain", f"Expected uncertain, got {st}"


def test_disagreement_gate_forces_uncertain():
    """Genuine contradiction between top-2 signals forces uncertain.

    sibling=0.90 (above present_threshold=0.65) and shape=0.20 (below
    missing_threshold=0.45) is a true contradiction — one says present,
    one says missing. Gate must fire.
    """
    config = _make_config()
    signals = Signals(sibling=0.90, shape=0.20)
    status, score, reason = fuse(signals, alignment_confidence=0.90, config=config)
    assert status == "uncertain", f"Expected uncertain due to disagreement gate, got {status}"


def test_non_contradicting_gap_does_not_trigger_gate():
    """Large gap that is NOT a genuine contradiction must not force uncertain.

    shape=0.90 (above present_threshold) and detect=0.15 (below missing_threshold)
    — but no sibling signal. Without sibling the top-2 available are shape and
    detect. These do genuinely contradict (one present, one missing zone), so
    this test verifies the gate fires correctly here.
    For the case where shape=0.90 and cad=0.52 (cad below present but above
    missing) — no genuine contradiction, gate must NOT fire.
    """
    config = _make_config()
    # shape=0.90 (present zone), cad=0.52 (uncertain zone, not missing zone)
    # top-2 by weight: shape=0.90, detect=None -> only 2 signals available
    # With sibling absent and detect absent: shape and cad are top-2
    # cad=0.52 > missing_threshold=0.45 -> NOT a genuine contradiction
    signals = Signals(shape=0.90, cad=0.52)
    status, score, reason = fuse(signals, alignment_confidence=0.90, config=config)
    # Weighted score = (0.25*0.90 + 0.15*0.52) / (0.25+0.15) = (0.225+0.078)/0.40 = 0.7575
    assert status == "present", (
        f"Expected present (cad in uncertain zone is not a contradiction), got {status}"
    )


def test_outlier_low_cad_does_not_trigger_gate():
    """CRITICAL: s_cad=0.15 must not force uncertain when top-2 high signals agree.

    weights: sibling=0.40, shape=0.25, detect=0.20, cad=0.15
    Top-2 by weight: sibling=0.90, shape=0.88 -> gap=0.02 < max_signal_gap=0.50
    Result must be 'present', not 'uncertain'.
    """
    config = _make_config()
    signals = Signals(sibling=0.90, shape=0.88, detect=0.85, cad=0.15)
    status, score, reason = fuse(signals, alignment_confidence=0.90, config=config)
    assert status == "present", (
        f"Expected present (low-weight s_cad must not trigger gate), got {status} "
        f"(score={score:.4f})"
    )


def test_alignment_gate_missing_to_uncertain():
    """Low alignment_confidence + missing status forces uncertain."""
    config = _make_config()
    # score=0.30 -> missing; but alignment_confidence=0.30 < min_alignment_conf=0.50
    signals = Signals(shape=0.30)
    status, score, reason = fuse(signals, alignment_confidence=0.30, config=config)
    assert status == "uncertain", f"Expected uncertain (alignment gate), got {status}"


def test_no_naming_import():
    """verify/fusion.py must not import from cadsight.cad.naming."""
    fusion_path = Path(__file__).parent.parent / "src" / "cadsight" / "verify" / "fusion.py"
    source = fusion_path.read_text(encoding="utf-8")
    forbidden = [
        "from cadsight.cad.naming",
        "from cadsight.cad import naming",
        "import cadsight.cad.naming",
        "from .naming",
    ]
    for pattern in forbidden:
        assert pattern not in source, f"fusion.py contains forbidden import: '{pattern}'"
