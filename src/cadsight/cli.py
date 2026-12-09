"""Typer CLI for CADSight.

Commands:
  run          Run the full pipeline on a case directory.
  check-setup  Print environment info (Python, PyTorch, CUDA, GPU).
"""

from __future__ import annotations

import sys
import traceback
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

app = typer.Typer(help="CADSight: CAD-to-real part verification CLI.")
console = Console()


def _parse_manual_box(raw: str | None) -> tuple[float, float, float, float] | None:
    """Parse 'x1,y1,x2,y2' string into a 4-tuple of floats."""
    if raw is None:
        return None
    parts = [s.strip() for s in raw.split(",")]
    if len(parts) != 4:
        raise typer.BadParameter("manual-box must have 4 comma-separated numbers: x1,y1,x2,y2")
    try:
        vals = tuple(float(p) for p in parts)
    except ValueError as exc:
        raise typer.BadParameter("manual-box coordinates must be numeric") from exc
    return (vals[0], vals[1], vals[2], vals[3])


@app.command()
def run(  # noqa: B008
    case_dir: Path = typer.Argument(..., help="Root directory of the case."),  # noqa: B008
    photo: str | None = typer.Option(None, help="Specific photo filename or path to process."),  # noqa: B008
    device: str = typer.Option("auto", help="Device: 'auto', 'cuda', or 'cpu'."),  # noqa: B008
    out: Path | None = typer.Option(None, help="Output base directory."),  # noqa: B008
    manual_box: str | None = typer.Option(  # noqa: B008
        None, "--manual-box", help="Optional assembly box x1,y1,x2,y2 in real image pixels."
    ),
    debug: bool = typer.Option(False, help="Show full traceback on error."),  # noqa: B008
) -> None:
    """Run the CADSight pipeline on a case directory."""
    from cadsight.errors import CadSightError
    from cadsight.pipeline import run_case
    from cadsight.schemas import RunReport

    parsed_box = _parse_manual_box(manual_box)

    photo_path: Path | None = None
    if photo is not None:
        p = Path(photo)
        photo_path = p if p.is_absolute() or p.exists() else case_dir / "real" / photo

    try:
        result = run_case(
            case_dir=case_dir,
            photo_path=photo_path,
            device=device,
            out_dir=out,
            manual_box=parsed_box,
        )
    except CadSightError as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        if debug:
            traceback.print_exc()
        raise typer.Exit(code=1) from exc
    except Exception as exc:  # noqa: BLE001
        console.print(f"[bold red]Unexpected error:[/bold red] {exc}")
        if debug:
            traceback.print_exc()
        raise typer.Exit(code=1) from exc

    # Normalise to list for display
    reports: list[RunReport] = result if isinstance(result, list) else [result]

    for report in reports:
        table = Table(title=f"{report.case_id} / {report.photo}")
        table.add_column("Part Name", style="cyan")
        table.add_column("Status", style="bold")
        table.add_column("Score")
        table.add_column("Reason")

        status_styles = {
            "present": "green",
            "missing": "red",
            "uncertain": "yellow",
            "not_verifiable": "dim",
        }

        for pr in report.parts:
            style = status_styles.get(pr.status, "white")
            score_str = f"{pr.score:.3f}" if pr.score is not None else "-"
            table.add_row(
                pr.part.name,
                f"[{style}]{pr.status}[/{style}]",
                score_str,
                pr.reason[:80] + ("..." if len(pr.reason) > 80 else ""),
            )

        console.print(table)
        console.print(
            f"[bold]Overall:[/bold] {report.summary.overall} | "
            f"Present: {report.summary.present} | "
            f"Missing: {report.summary.missing} | "
            f"Uncertain: {report.summary.uncertain} | "
            f"Not verifiable: {report.summary.not_verifiable}"
        )


@app.command()
def check_setup() -> None:
    """Print environment info: Python, PyTorch, CUDA, GPU."""
    import torch

    console.print(f"Python: {sys.version}")
    console.print(f"PyTorch: {torch.__version__}")
    cuda_avail = torch.cuda.is_available()
    console.print(f"CUDA available: {cuda_avail}")
    if cuda_avail:
        gpu_name = torch.cuda.get_device_name(0)
        vram_mb = torch.cuda.get_device_properties(0).total_memory / 1e6
        console.print(f"GPU: {gpu_name}")
        console.print(f"VRAM: {vram_mb:.0f} MB")
    else:
        console.print("GPU: none")
        console.print("VRAM: n/a")
