"""Extract zip archives into a temporary extraction folder."""

from __future__ import annotations

import zipfile
from pathlib import Path

from cadsight.errors import InputError


def extract_zip(zip_path: Path, case_dir: Path) -> Path:
    """Extract zip_path into case_dir/_extracted/ and return the extraction folder.

    Args:
        zip_path: Path to the zip file.
        case_dir: Case root directory.

    Returns:
        Path to the extraction directory (case_dir / "_extracted").

    Raises:
        InputError: If zip_path does not exist or is not a valid zip file.
    """
    if not zip_path.exists():
        raise InputError(f"Zip file not found: {zip_path}")

    if not zipfile.is_zipfile(zip_path):
        raise InputError(f"Not a valid zip file: {zip_path}")

    extraction_dir = case_dir / "_extracted"

    # Idempotent: if the extraction folder already has files, skip re-extracting.
    if extraction_dir.exists() and any(extraction_dir.iterdir()):
        return extraction_dir

    extraction_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extraction_dir)

    return extraction_dir
