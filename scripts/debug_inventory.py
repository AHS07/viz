"""Debug script: load both cases, produce colourised overlays, print part tables.

Usage:
    cd d:\\git\\viz && .venv\\Scripts\\python.exe scripts/debug_inventory.py

Outputs:
    outputs/case_01/debug/mask_overlay.png
    outputs/case_01/debug/contour_overlay.png
    outputs/case_02/debug/mask_overlay.png
    outputs/case_02/debug/contour_overlay.png
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

# Ensure src/ is on the path when running from project root
_SRC = Path(__file__).parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from rich.console import Console  # noqa: E402
from rich.table import Table  # noqa: E402

from cadsight.cad.inventory import build_inventory  # noqa: E402
from cadsight.cad.mask_decoder import decode_mask  # noqa: E402
from cadsight.io.loader import load_case  # noqa: E402

console = Console()

CASES = [
    Path(__file__).parent.parent / "data" / "cases" / "case_01",
    Path(__file__).parent.parent / "data" / "cases" / "case_02",
]

# Distinct colours (BGR) for up to 40 stencil values, cycling if needed.
_PALETTE = [
    (255, 0, 0),
    (0, 255, 0),
    (0, 0, 255),
    (255, 255, 0),
    (255, 0, 255),
    (0, 255, 255),
    (128, 0, 0),
    (0, 128, 0),
    (0, 0, 128),
    (128, 128, 0),
    (128, 0, 128),
    (0, 128, 128),
    (255, 128, 0),
    (255, 0, 128),
    (0, 255, 128),
    (128, 255, 0),
    (0, 128, 255),
    (128, 0, 255),
    (64, 0, 0),
    (0, 64, 0),
    (0, 0, 64),
    (64, 64, 0),
    (64, 0, 64),
    (0, 64, 64),
    (192, 64, 0),
    (64, 192, 0),
    (0, 64, 192),
    (192, 0, 64),
    (0, 192, 64),
    (64, 0, 192),
    (200, 100, 50),
    (50, 200, 100),
    (100, 50, 200),
    (200, 50, 100),
    (100, 200, 50),
    (50, 100, 200),
    (150, 75, 25),
    (25, 150, 75),
    (75, 25, 150),
    (150, 25, 75),
]


def colour_for(stencil_value: int) -> tuple[int, int, int]:
    return _PALETTE[(stencil_value - 1) % len(_PALETTE)]


def process_case(case_dir: Path) -> None:
    case_id = case_dir.name
    console.rule(f"[bold cyan]{case_id}")

    # --- Load inputs ---------------------------------------------------------
    inputs = load_case(case_dir)
    render = cv2.imread(str(inputs.render_path))
    if render is None:
        console.print(f"[red]Cannot read render: {inputs.render_path}")
        return
    render_h, render_w = render.shape[:2]

    # --- Decode mask ---------------------------------------------------------
    decode_result = decode_mask(
        inputs.mask_path,
        inputs.parts,
        (render_h, render_w),
    )
    stencil_map = decode_result.stencil_map
    console.print(
        f"Mask encoding: [green]{decode_result.encoding_name}[/green]  "
        f"Render: {render_w}x{render_h}"
    )

    # --- Build inventory -----------------------------------------------------
    inventory = build_inventory(stencil_map, inputs.parts, render, case_id)

    # --- Output directory ----------------------------------------------------
    out_dir = Path(__file__).parent.parent / "outputs" / case_id / "debug"
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- Mask overlay --------------------------------------------------------
    # White background, then coloured regions at 50% alpha
    white = np.full_like(render, 255)
    colour_layer = white.copy()

    for part in inventory.parts:
        if part.visibility == "not_verifiable":
            continue
        sv = part.stencil_value
        part_mask = stencil_map == sv
        colour_layer[part_mask] = colour_for(sv)

    mask_overlay = cv2.addWeighted(render, 0.5, colour_layer, 0.5, 0)
    cv2.imwrite(str(out_dir / "mask_overlay.png"), mask_overlay)
    console.print(f"  Saved: {out_dir / 'mask_overlay.png'}")

    # --- Contour overlay -----------------------------------------------------
    contour_overlay = render.copy()

    for part in inventory.parts:
        if part.visibility == "not_verifiable" or not part.contour:
            continue
        sv = part.stencil_value
        colour = colour_for(sv)

        # Draw contour
        pts = np.array(part.contour, dtype=np.int32).reshape((-1, 1, 2))
        cv2.drawContours(contour_overlay, [pts], -1, colour, 2)

        # Label: stencil value and area
        cx, cy = int(part.centroid[0]), int(part.centroid[1])
        label = f"sv={sv} a={part.area_px}"
        cv2.putText(
            contour_overlay,
            label,
            (cx - 20, cy),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            colour,
            1,
            cv2.LINE_AA,
        )

    cv2.imwrite(str(out_dir / "contour_overlay.png"), contour_overlay)
    console.print(f"  Saved: {out_dir / 'contour_overlay.png'}")

    # --- Rich table ----------------------------------------------------------
    table = Table(
        title=f"{case_id} parts",
        show_header=True,
        header_style="bold magenta",
    )
    table.add_column("stencil_value", justify="right")
    table.add_column("name")
    table.add_column("area_px", justify="right")
    table.add_column("visibility")
    table.add_column("role")
    table.add_column("centroid_x", justify="right")
    table.add_column("centroid_y", justify="right")

    for part in sorted(inventory.parts, key=lambda p: p.stencil_value):
        vis_style = "green" if part.visibility == "visible" else "dim"
        table.add_row(
            str(part.stencil_value),
            part.name,
            str(part.area_px),
            f"[{vis_style}]{part.visibility}[/{vis_style}]",
            part.role,
            f"{part.centroid[0]:.1f}",
            f"{part.centroid[1]:.1f}",
        )

    console.print(table)

    visible_count = sum(1 for p in inventory.parts if p.visibility == "visible")
    console.print(
        f"Total: {len(inventory.parts)} parts, "
        f"{visible_count} visible, "
        f"{len(inventory.parts) - visible_count} not_verifiable"
    )
    console.print()


def main() -> None:
    for case_dir in CASES:
        if not case_dir.exists():
            console.print(f"[yellow]Case directory not found: {case_dir}")
            continue
        process_case(case_dir)


if __name__ == "__main__":
    main()
