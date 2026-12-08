"""CPU tests for report/writer.py.

Builds a minimal RunReport using Pydantic constructors directly (no inference)
and verifies that write_report produces all expected output files with correct
content. No GPU required.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from cadsight.schemas import (
    AlignmentInfo,
    CadPart,
    PartResult,
    RunReport,
    RunSummary,
    Signals,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_cad_part(stencil_value: int, name: str = "test_part") -> CadPart:
    """Return a minimal CadPart for testing."""
    return CadPart(
        stencil_value=stencil_value,
        name=name,
        display_type=name,
        instance_index=None,
        visibility="visible",
        area_px=100,
        bbox=(10, 10, 10, 10),
        centroid=(15.0, 15.0),
        contour=[(10, 10), (20, 10), (20, 20), (10, 20)],
        support_stencil=None,
        role="small",
        part_type_id=0,
        reference_crop=np.zeros((10, 10, 3), dtype=np.uint8),
    )


def _make_minimal_report() -> RunReport:
    """Return a minimal RunReport with 1 present PartResult."""
    part = _make_cad_part(stencil_value=1, name="bolt_01")
    part_result = PartResult(
        part=part,
        status="present",
        score=0.82,
        signals=Signals(sibling=0.85, cad=0.70, shape=0.80, detect=0.75),
        real_polygon=[(10.0, 10.0), (20.0, 10.0), (20.0, 20.0), (10.0, 20.0)],
        reason="Present: strong sibling match (0.85) and shape agreement (0.80).",
    )

    summary = RunSummary(
        total=1,
        present=1,
        missing=0,
        uncertain=0,
        not_verifiable=0,
        overall="pass",
    )

    alignment = AlignmentInfo(
        method="corners",
        confidence=0.95,
        homography=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    )

    return RunReport(
        case_id="test_case",
        photo="photo_01.png",
        alignment=alignment,
        summary=summary,
        parts=[part_result],
        unexpected=[],
        timings_ms={"stage_1": 100.0, "stage_2": 200.0},
        device="cpu",
        peak_vram_mb=None,
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_write_report_creates_all_files(tmp_path: Path) -> None:
    """write_report creates report.json, parts.csv, and all 3 overlay PNGs."""
    from cadsight.report.writer import write_report

    report = _make_minimal_report()
    h, w = 50, 50
    dummy_img = np.full((h, w, 3), 128, dtype=np.uint8)

    write_report(
        report=report,
        cad_overlay_img=dummy_img,
        real_overlay_img=dummy_img,
        alignment_overlay_img=dummy_img,
        out_dir=tmp_path,
    )

    expected_files = [
        "report.json",
        "parts.csv",
        "cad_overlay.png",
        "real_overlay.png",
        "alignment_overlay.png",
    ]
    for fname in expected_files:
        assert (tmp_path / fname).exists(), f"Expected file not found: {fname}"


def test_report_json_round_trips(tmp_path: Path) -> None:
    """report.json round-trips through RunReport.model_validate_json."""
    from cadsight.report.writer import write_report

    report = _make_minimal_report()
    h, w = 50, 50
    dummy_img = np.full((h, w, 3), 128, dtype=np.uint8)

    write_report(
        report=report,
        cad_overlay_img=dummy_img,
        real_overlay_img=dummy_img,
        alignment_overlay_img=dummy_img,
        out_dir=tmp_path,
    )

    json_text = (tmp_path / "report.json").read_text(encoding="utf-8")
    loaded = RunReport.model_validate_json(json_text)
    assert isinstance(loaded, RunReport)
    assert loaded.case_id == report.case_id
    assert loaded.summary.overall == "pass"
    assert len(loaded.parts) == 1
    assert loaded.parts[0].status == "present"


def test_parts_csv_header_and_row(tmp_path: Path) -> None:
    """parts.csv has the correct header and one data row for 1 PartResult."""
    from cadsight.report.writer import write_report

    report = _make_minimal_report()
    h, w = 50, 50
    dummy_img = np.full((h, w, 3), 128, dtype=np.uint8)

    write_report(
        report=report,
        cad_overlay_img=dummy_img,
        real_overlay_img=dummy_img,
        alignment_overlay_img=dummy_img,
        out_dir=tmp_path,
    )

    csv_path = tmp_path / "parts.csv"
    with csv_path.open(encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)

    expected_columns = {
        "stencil_value",
        "name",
        "display_type",
        "status",
        "score",
        "s_sibling",
        "s_cad",
        "s_shape",
        "s_detect",
        "reason",
    }
    assert expected_columns == set(reader.fieldnames or []), (
        f"CSV header mismatch: got {reader.fieldnames}"
    )
    assert len(rows) == 1, f"Expected 1 data row, got {len(rows)}"
    assert rows[0]["status"] == "present"
    assert rows[0]["stencil_value"] == "1"


def test_write_report_creates_out_dir(tmp_path: Path) -> None:
    """write_report creates out_dir with parents if it does not exist."""
    from cadsight.report.writer import write_report

    report = _make_minimal_report()
    h, w = 10, 10
    dummy_img = np.full((h, w, 3), 0, dtype=np.uint8)

    nested_dir = tmp_path / "case_01" / "photo_01"
    assert not nested_dir.exists()

    write_report(
        report=report,
        cad_overlay_img=dummy_img,
        real_overlay_img=dummy_img,
        alignment_overlay_img=dummy_img,
        out_dir=nested_dir,
    )

    assert nested_dir.exists()
    assert (nested_dir / "report.json").exists()
