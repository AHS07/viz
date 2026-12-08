"""Discover and validate all input files for a case directory."""

from __future__ import annotations

import json
import re
from pathlib import Path

from cadsight.errors import InputError, MaskResolutionError
from cadsight.schemas import CaseInputs, JsonPart
from cadsight.utils.logging import get_logger

logger = get_logger("io.loader")

_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}


def _normalise_stem(stem: str) -> str:
    """Lowercase, strip 'mask_' prefix, remove trailing copy suffixes like ' (1)'."""
    s = stem.lower()
    s = re.sub(r"^mask_", "", s)
    s = re.sub(r"\s*\(\d+\)\s*$", "", s)
    return s.strip()


def _resolve_mask(declared_name: str, search_paths: list[Path]) -> Path:
    """Resolve the mask file from declared JSON key name.

    Resolution order:
    1. Exact filename match in any search path.
    2. Normalised stem match (lowercase, strip mask_ prefix, strip copy suffixes).
    3. Single BMP fallback: exactly one .bmp anywhere in search paths.
    4. Raise MaskResolutionError with candidates listed.

    Args:
        declared_name: The mask filename as declared in the JSON top-level key.
        search_paths: Directories to search (case_dir and _extracted/ if present).

    Returns:
        Resolved Path to the mask file.

    Raises:
        MaskResolutionError: If mask cannot be found unambiguously.
    """
    # Step 1: exact match
    for sp in search_paths:
        candidate = sp / declared_name
        if candidate.exists():
            return candidate

    # Collect all BMPs across search paths, deduplicated by resolved path
    seen_resolved: set[Path] = set()
    all_bmps: list[Path] = []
    for sp in search_paths:
        if sp.exists():
            for bmp in list(sp.glob("*.bmp")) + list(sp.glob("*.BMP")):
                resolved = bmp.resolve()
                if resolved not in seen_resolved:
                    seen_resolved.add(resolved)
                    all_bmps.append(bmp)

    # Step 2: normalised stem match
    declared_stem = _normalise_stem(Path(declared_name).stem)
    for bmp in all_bmps:
        if _normalise_stem(bmp.stem) == declared_stem:
            return bmp

    # Step 3: single BMP fallback
    if len(all_bmps) == 1:
        logger.warning(
            "Mask name mismatch: declared '%s' but only BMP found is '%s'. Using it.",
            declared_name,
            all_bmps[0].name,
        )
        return all_bmps[0]

    candidates = [str(p) for p in all_bmps]
    raise MaskResolutionError(
        f"Cannot resolve mask '{declared_name}'. Candidates found: {candidates or '(none)'}"
    )


def load_case(case_dir: Path) -> CaseInputs:
    """Discover and validate all input files for a case.

    Args:
        case_dir: Root directory of the case (e.g. data/cases/case_01).

    Returns:
        CaseInputs with all resolved paths and loaded JSON parts.

    Raises:
        InputError: JSON not found, render not found, or no photos found.
        MaskResolutionError: Mask cannot be matched to the JSON key.
    """
    case_dir = case_dir.resolve()
    case_id = case_dir.name

    # --- Find JSON (exactly one, not inside real/, not ground_truth.json) ---
    json_files = [
        p for p in case_dir.glob("*.json") if p.parent == case_dir and p.name != "ground_truth.json"
    ]
    if len(json_files) == 0:
        raise InputError(f"No JSON file found in {case_dir}")
    if len(json_files) > 1:
        raise InputError(f"Multiple JSON files found in {case_dir}: {[p.name for p in json_files]}")
    json_path = json_files[0]

    # --- Parse JSON ----------------------------------------------------------
    with json_path.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)

    if not isinstance(raw, dict) or len(raw) != 1:
        raise InputError(
            f"JSON must have exactly one top-level key (the mask filename). "
            f"Got {list(raw.keys())!r} in {json_path}"
        )

    declared_mask_name: str = next(iter(raw))
    parts_raw: list[dict] = raw[declared_mask_name]

    parts: list[JsonPart] = []
    for entry in parts_raw:
        parts.append(
            JsonPart(
                name=entry["Name"],
                stencil_value=int(entry["StencilValue"]),
                node_id=str(entry["NodeId"]),
            )
        )

    # --- Resolve mask --------------------------------------------------------
    extracted_dir = case_dir / "_extracted"
    search_paths = [case_dir]
    if extracted_dir.exists():
        search_paths.append(extracted_dir)

    # Also check for a zip and extract if present
    zips = list(case_dir.glob("*.zip"))
    if zips and not extracted_dir.exists():
        from cadsight.io.archive import extract_zip

        extracted_dir = extract_zip(zips[0], case_dir)
        search_paths.append(extracted_dir)

    mask_path = _resolve_mask(declared_mask_name, search_paths)

    # --- Find render and photos ----------------------------------------------
    # Images directly in case_dir (not in real/) that are not the mask
    real_dir = case_dir / "real"
    top_level_images = [
        p
        for p in case_dir.iterdir()
        if p.suffix.lower() in _IMAGE_SUFFIXES and p.parent == case_dir
    ]

    # Render: the top-level image that is not the mask
    render_candidates = [p for p in top_level_images if p.resolve() != mask_path.resolve()]
    if len(render_candidates) == 0:
        raise InputError(f"No render image found in {case_dir} (excluding mask).")
    if len(render_candidates) > 1:
        # Pick the one that is not in real/; all should be top-level here
        logger.warning(
            "Multiple render candidates in %s: %s. Using first.",
            case_dir,
            [p.name for p in render_candidates],
        )
    render_path = render_candidates[0]

    # Photos: everything in real/
    if not real_dir.exists():
        raise InputError(f"No 'real/' subdirectory found in {case_dir}.")
    photo_paths = sorted(p for p in real_dir.iterdir() if p.suffix.lower() in _IMAGE_SUFFIXES)
    if not photo_paths:
        raise InputError(f"No photo images found in {real_dir}.")

    # --- Validate files open -------------------------------------------------
    import cv2

    for path in [mask_path, render_path] + photo_paths:
        img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise InputError(f"Cannot read image file: {path}")

    return CaseInputs(
        case_id=case_id,
        json_path=json_path,
        mask_path=mask_path,
        render_path=render_path,
        photo_paths=photo_paths,
        parts=parts,
    )
