"""Structured report writer for one CADSight run.

Writes report.json, parts.csv, cad_overlay.png, real_overlay.png, and
alignment_overlay.png to the specified output directory. The caller
determines the output path.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from cadsight.cad.naming import normalise as normalise_name
from cadsight.schemas import RunReport


def _ndarray_fallback(obj: Any) -> Any:
    """JSON fallback that converts np.ndarray to None so they are omitted.

    Pydantic v2 raises when it encounters ndarray during JSON serialisation.
    CadPart.reference_crop and ProjectedPart.real_mask are excluded from the
    report JSON; all other non-serialisable types become null.

    Args:
        obj: Unrecognised object encountered during serialisation.

    Returns:
        None for np.ndarray; raises TypeError for anything else.
    """
    if isinstance(obj, np.ndarray):
        return None
    raise TypeError(f"Object of type {type(obj)} is not JSON serialisable")


def write_report(
    report: RunReport,
    cad_overlay_img: np.ndarray,
    real_overlay_img: np.ndarray,
    alignment_overlay_img: np.ndarray,
    out_dir: Path,
) -> None:
    """Write all report artefacts to out_dir.

    Creates out_dir (and any parents) if it does not exist. Writes:
      - report.json: JSON-serialised RunReport.
      - parts.csv: tabular summary of per-part results.
      - cad_overlay.png: CAD render with status overlays.
      - real_overlay.png: Real photo with status overlays.
      - alignment_overlay.png: 50% blend of warped render and real photo.

    Args:
        report: RunReport Pydantic model instance.
        cad_overlay_img: (H, W, 3) uint8 RGB overlay image for the CAD render.
        real_overlay_img: (H, W, 3) uint8 RGB overlay image for the real photo.
        alignment_overlay_img: (H, W, 3) uint8 RGB alignment blend image.
        out_dir: Path where all output files are written.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    # Populate display-only normalised type labels for reporting (never used algorithmically).
    display_parts = []
    for pr in report.parts:
        disp_type, inst_idx = normalise_name(pr.part.name)
        display_part = pr.part.model_copy(
            update={"display_type": disp_type, "instance_index": inst_idx}
        )
        display_parts.append(pr.model_copy(update={"part": display_part}))
    report = report.model_copy(update={"parts": display_parts})

    # --- report.json ---------------------------------------------------------
    # Use fallback to handle np.ndarray fields in CadPart (reference_crop)
    # and ProjectedPart (real_mask): they are excluded from the JSON output.
    (out_dir / "report.json").write_text(
        report.model_dump_json(indent=2, fallback=_ndarray_fallback), encoding="utf-8"
    )

    # --- parts.csv -----------------------------------------------------------
    csv_path = out_dir / "parts.csv"
    fieldnames = [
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
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for pr in report.parts:
            writer.writerow(
                {
                    "stencil_value": pr.part.stencil_value,
                    "name": pr.part.name,
                    "display_type": pr.part.display_type,
                    "status": pr.status,
                    "score": pr.score if pr.score is not None else "",
                    "s_sibling": pr.signals.sibling if pr.signals.sibling is not None else "",
                    "s_cad": pr.signals.cad if pr.signals.cad is not None else "",
                    "s_shape": pr.signals.shape if pr.signals.shape is not None else "",
                    "s_detect": pr.signals.detect if pr.signals.detect is not None else "",
                    "reason": pr.reason,
                }
            )

    # --- Overlay PNGs --------------------------------------------------------
    # Inputs are RGB; cv2.imwrite expects BGR.
    cv2.imwrite(str(out_dir / "cad_overlay.png"), cv2.cvtColor(cad_overlay_img, cv2.COLOR_RGB2BGR))
    cv2.imwrite(
        str(out_dir / "real_overlay.png"), cv2.cvtColor(real_overlay_img, cv2.COLOR_RGB2BGR)
    )
    cv2.imwrite(
        str(out_dir / "alignment_overlay.png"),
        cv2.cvtColor(alignment_overlay_img, cv2.COLOR_RGB2BGR),
    )
