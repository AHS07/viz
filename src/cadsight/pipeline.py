"""Full pipeline orchestrator for CADSight.

Runs all 13 stages for one (or all) photos in a case directory, collects
per-stage timings, and writes report artefacts to the output directory.

Performance notes:
- OWLv2 is called ONCE per photo, before the per-part loop.
- DINOv2 crops are batched: all real/cad/bg crops collected then embedded
  together in one forward pass.
- SAM2 is skipped for large parts; the real silhouette mask is used instead.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from cadsight.errors import CadSightError
from cadsight.schemas import (
    AlignmentInfo,
    PartResult,
    RunReport,
    RunSummary,
    Signals,
)
from cadsight.utils.logging import get_logger
from cadsight.utils.timing import StageTimer

logger = get_logger("pipeline")


def _resolve_device(device: str) -> str:
    """Resolve 'auto' to 'cuda' or 'cpu'.

    Args:
        device: 'auto', 'cuda', or 'cpu'.

    Returns:
        'cuda' or 'cpu'.
    """
    if device == "auto":
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def _run_single_photo(
    case_dir: Path,
    photo_path: Path,
    device: str,
    out_dir: Path,
    config_path: Path | None,
) -> RunReport:
    """Run the full pipeline for one photo and write outputs to out_dir.

    Args:
        case_dir: Root directory of the case.
        photo_path: Path to the real photo image.
        device: Resolved device string ('cuda' or 'cpu').
        out_dir: Directory where report artefacts are written.
        config_path: Optional path to a custom config YAML.

    Returns:
        RunReport for this photo.

    Raises:
        CadSightError: On any recoverable pipeline error.
    """
    from cadsight.align.layout import fit_layout
    from cadsight.align.refine import refine_with_lightglue
    from cadsight.cad.inventory import assign_part_type_ids, build_inventory
    from cadsight.cad.mask_decoder import decode_mask
    from cadsight.config import get_config, load_config
    from cadsight.io.loader import load_case
    from cadsight.models.registry import get_registry
    from cadsight.real.assembly import localise_assembly
    from cadsight.real.candidates import SAM2CandidateSource, project_parts
    from cadsight.report.writer import write_report
    from cadsight.verify.assignment import assign
    from cadsight.verify.fusion import fuse
    from cadsight.verify.reasons import build_reason
    from cadsight.verify.siblings import compute_sibling_signal
    from cadsight.verify.signals import (
        _crop_to_mask,
    )
    from cadsight.viz.overlays import alignment_overlay, cad_overlay, real_overlay

    config = load_config(config_path) if config_path is not None else get_config()

    timings: dict[str, float] = {}
    registry = get_registry()

    # -------------------------------------------------------------------------
    # Stage 1: Load inputs
    # -------------------------------------------------------------------------
    with StageTimer(timings, "load_inputs"):
        inputs = load_case(case_dir)
        photo_rgb = cv2.imread(str(photo_path))
        if photo_rgb is None:
            raise CadSightError(f"Cannot read photo: {photo_path}")
        photo_rgb = cv2.cvtColor(photo_rgb, cv2.COLOR_BGR2RGB)
        render_bgr = cv2.imread(str(inputs.render_path))
        if render_bgr is None:
            raise CadSightError(f"Cannot read render: {inputs.render_path}")
        render_rgb = cv2.cvtColor(render_bgr, cv2.COLOR_BGR2RGB)

    # -------------------------------------------------------------------------
    # Stage 2: Decode mask
    # -------------------------------------------------------------------------
    with StageTimer(timings, "decode_mask"):
        render_h, render_w = render_rgb.shape[:2]
        decode_result = decode_mask(
            inputs.mask_path,
            inputs.parts,
            render_size=(render_h, render_w),
        )
        stencil_map = decode_result.stencil_map

    # -------------------------------------------------------------------------
    # Stage 3: Build inventory
    # -------------------------------------------------------------------------
    with StageTimer(timings, "build_inventory"):
        inventory = build_inventory(stencil_map, inputs.parts, render_rgb, inputs.case_id)

    # -------------------------------------------------------------------------
    # Stage 4: Localise assembly
    # -------------------------------------------------------------------------
    with StageTimer(timings, "localise_assembly"):
        real_sil, _real_box = localise_assembly(photo_rgb, inventory.silhouette, config)

    # -------------------------------------------------------------------------
    # Stage 5: Align
    # -------------------------------------------------------------------------
    with StageTimer(timings, "fit_layout"):
        H_init, method, conf = fit_layout(inventory.silhouette, real_sil, config)

    with StageTimer(timings, "refine"):
        if config.align.use_refinement:
            H, conf = refine_with_lightglue(
                H_init,
                render_rgb,
                photo_rgb,
                inventory.silhouette,
                real_sil,
                config,
            )
            if conf > timings.get("_init_conf", 0):
                method = "refined"
        else:
            H = H_init

    alignment_info = AlignmentInfo(
        method=method,
        confidence=conf,
        homography=H.tolist(),
    )

    # -------------------------------------------------------------------------
    # Stage 6: Assign part_type_ids via DINOv2 clustering
    # -------------------------------------------------------------------------
    with StageTimer(timings, "assign_part_type_ids"):
        dinov2 = registry.get("dinov2")
        inventory = assign_part_type_ids(inventory, dinov2, config)

    visible_parts = [p for p in inventory.parts if p.visibility == "visible"]

    # -------------------------------------------------------------------------
    # Stage 7: Project parts + get SAM2 candidates
    # SAM2 is skipped for large parts (use real silhouette — no inference cost).
    # -------------------------------------------------------------------------
    with StageTimer(timings, "project_parts"):
        projected = project_parts(inventory, H, photo_rgb.shape[:2], conf, config)

    candidate_source = SAM2CandidateSource()
    all_candidates: dict[int, list[np.ndarray]] = {}

    with StageTimer(timings, "get_candidates"):
        part_role: dict[int, str] = {p.stencil_value: p.role for p in inventory.parts}

        # Collect small-part centroids for single-encode batched SAM2 prediction
        small_centroids: dict[int, tuple[float, float]] = {}
        for sv, proj in projected.items():
            if part_role.get(sv) == "large":
                all_candidates[sv] = [real_sil]
            else:
                small_centroids[sv] = proj.real_centroid

        # Encode image once; predict all small parts without re-encoding
        if small_centroids:
            batched = candidate_source.get_all_candidates_batched(photo_rgb, small_centroids)
            all_candidates.update(batched)

    # -------------------------------------------------------------------------
    # Stage 7b: OWLv2 detection — run ONCE for the whole image
    # -------------------------------------------------------------------------
    with StageTimer(timings, "owlv2_detect"):
        owlv2 = registry.get("owlv2")
        whole_image_detections = owlv2.detect(
            photo_rgb, config.detect.prompts, score_threshold=0.05
        )

    # -------------------------------------------------------------------------
    # Stage 8: Compute shape signal + best mask (no model needed)
    #          Then batch all DINOv2 crops in one pass.
    # -------------------------------------------------------------------------
    with StageTimer(timings, "shape_signals"):
        from cadsight.verify.signals import _compute_shape_signal

        best_masks: dict[int, np.ndarray | None] = {}
        shape_scores: dict[int, float] = {}

        for part in visible_parts:
            sv = part.stencil_value
            if sv not in projected:
                best_masks[sv] = None
                shape_scores[sv] = 0.0
                continue
            proj = projected[sv]
            candidates = all_candidates.get(sv, [])
            s_shape, best_mask = _compute_shape_signal(candidates, proj)

            # Occlusion penalty: if the best SAM2 mask strongly overlaps another
            # projected part's mask, the shape signal is measuring the wrong object.
            # Penalise by multiplying shape by (1 - overlap_fraction).
            if best_mask is not None and part.role == "small":
                for other_sv, other_proj in projected.items():
                    if other_sv == sv:
                        continue
                    if other_proj.real_mask is None:
                        continue
                    # Overlap = intersection of best_mask with other part's projected mask
                    intersection = int(np.logical_and(best_mask, other_proj.real_mask).sum())
                    best_area = int(best_mask.sum())
                    if best_area > 0:
                        overlap_frac = intersection / best_area
                        if overlap_frac > 0.4:
                            # Large fraction of the SAM2 mask belongs to another part
                            s_shape = s_shape * (1.0 - overlap_frac)
                            break

            best_masks[sv] = best_mask
            shape_scores[sv] = s_shape

    with StageTimer(timings, "dinov2_batch"):
        # Collect crops for all small parts: real, cad_ref, background
        small_parts_projected = [
            (p, projected[p.stencil_value])
            for p in visible_parts
            if p.role == "small" and p.stencil_value in projected
        ]

        real_crops: list[np.ndarray] = []
        cad_ref_crops: list[np.ndarray] = []
        bg_crops: list[np.ndarray] = []
        small_svs: list[int] = []

        for part, proj in small_parts_projected:
            sv = part.stencil_value
            small_svs.append(sv)

            # Real crop
            bm = best_masks.get(sv)
            fallback_bbox = proj.search_window_bbox
            if bm is not None:
                rc = _crop_to_mask(photo_rgb, bm, fallback_bbox)
            else:
                rc = _crop_to_mask(
                    photo_rgb, np.zeros(photo_rgb.shape[:2], dtype=bool), fallback_bbox
                )
            real_crops.append(rc)

            # CAD reference crop (already 224×224)
            cad_ref_crops.append(
                part.reference_crop
                if part.reference_crop is not None
                else np.full((224, 224, 3), 127, dtype=np.uint8)
            )

            # Background crop
            bg_crop_img = _crop_to_mask(
                photo_rgb,
                _get_bg_mask(part, proj, projected, inventory, photo_rgb),
                fallback_bbox,
            )
            bg_crops.append(bg_crop_img)

        # Single batched embed call per crop set
        if real_crops:
            all_real_embs = dinov2.embed(real_crops)  # (N, 1536)
            all_cad_embs = dinov2.embed(cad_ref_crops)  # (N, 1536)
            all_bg_embs = dinov2.embed(bg_crops)  # (N, 1536)
        else:
            all_real_embs = np.empty((0, 1536), dtype=np.float32)
            all_cad_embs = np.empty((0, 1536), dtype=np.float32)
            all_bg_embs = np.empty((0, 1536), dtype=np.float32)

        # Distribute embeddings by sv
        roi_embeddings: dict[int, np.ndarray] = {}
        cad_embeddings_map: dict[int, np.ndarray] = {}
        bg_embeddings: dict[int, np.ndarray] = {}
        for i, sv in enumerate(small_svs):
            roi_embeddings[sv] = all_real_embs[i]
            cad_embeddings_map[sv] = all_cad_embs[i]
            bg_embeddings[sv] = all_bg_embs[i]

    # -------------------------------------------------------------------------
    # Stage 8b: Build per-part signals from cached embeddings + precomputed detections
    # -------------------------------------------------------------------------
    with StageTimer(timings, "build_signals"):
        raw_signals: dict[int, Signals] = {}
        detect_scores_map: dict[int, float] = {}

        for part in visible_parts:
            sv = part.stencil_value
            if sv not in projected:
                continue
            proj = projected[sv]
            s_shape = shape_scores.get(sv, 0.0)

            if part.role == "large":
                raw_signals[sv] = Signals(shape=s_shape)
                detect_scores_map[sv] = 0.0
                continue

            # s_cad from cached embeddings
            real_emb = roi_embeddings.get(sv, np.zeros(1536, dtype=np.float32))
            cad_emb = cad_embeddings_map.get(sv, np.zeros(1536, dtype=np.float32))
            bg_emb = bg_embeddings.get(sv, np.zeros(1536, dtype=np.float32))

            raw_cad = _cosine_sim(real_emb, cad_emb) - _cosine_sim(real_emb, bg_emb)
            s_cad = _sigmoid(raw_cad, config.fusion.cad_sigmoid_scale)

            # s_detect from precomputed whole-image detections
            sw = proj.search_window_bbox
            s_detect = 0.0
            for det in whole_image_detections:
                x1, y1, x2, y2 = det["box_xyxy"]
                det_xywh = (int(x1), int(y1), int(x2 - x1), int(y2 - y1))
                iou = _box_iou(sw, det_xywh)
                if iou > 0.1:
                    s_detect = max(s_detect, float(det["score"]))

            raw_signals[sv] = Signals(cad=s_cad, shape=s_shape, detect=s_detect)
            detect_scores_map[sv] = s_detect

    # -------------------------------------------------------------------------
    # Stage 8c: Sibling signal for small parts
    # -------------------------------------------------------------------------
    with StageTimer(timings, "sibling_signal"):
        for part in visible_parts:
            sv = part.stencil_value
            if sv not in projected or part.role != "small":
                continue
            sib_score = compute_sibling_signal(
                part=part,
                all_parts=visible_parts,
                real_roi_embeddings=roi_embeddings,
                cad_embeddings=cad_embeddings_map,
                detect_scores=detect_scores_map,
                background_embeddings=bg_embeddings,
                config=config,
            )
            if sib_score is not None:
                existing = raw_signals[sv]
                raw_signals[sv] = existing.model_copy(update={"sibling": sib_score})

    # -------------------------------------------------------------------------
    # Stage 9: Fuse signals -> status, score, reason
    # -------------------------------------------------------------------------
    with StageTimer(timings, "fuse"):
        part_results: list[PartResult] = []

        for part in inventory.parts:
            sv = part.stencil_value

            if part.visibility == "not_verifiable":
                reason = build_reason("not_verifiable", Signals(), conf)
                part_results.append(
                    PartResult(
                        part=part,
                        status="not_verifiable",
                        score=None,
                        signals=Signals(),
                        real_polygon=None,
                        reason=reason,
                        best_candidate_mask=None,
                    )
                )
                continue

            if sv not in projected:
                reason = build_reason("not_verifiable", Signals(), conf)
                part_results.append(
                    PartResult(
                        part=part,
                        status="not_verifiable",
                        score=None,
                        signals=Signals(),
                        real_polygon=None,
                        reason=reason,
                        best_candidate_mask=None,
                    )
                )
                continue

            signals = raw_signals.get(sv, Signals())
            status, score, reason = fuse(signals, conf, config)

            # Build real_polygon from best mask contour
            real_polygon: list[tuple[float, float]] | None = None
            best_mask = best_masks.get(sv)
            if best_mask is not None and best_mask.any():
                mask_u8 = best_mask.astype(np.uint8) * 255
                contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if contours:
                    largest = max(contours, key=cv2.contourArea)
                    real_polygon = [(float(pt[0][0]), float(pt[0][1])) for pt in largest]

            part_results.append(
                PartResult(
                    part=part,
                    status=status,
                    score=score,
                    signals=signals,
                    real_polygon=real_polygon,
                    reason=reason,
                    best_candidate_mask=best_mask,
                )
            )

    # -------------------------------------------------------------------------
    # Stage 10: One-to-one assignment
    # -------------------------------------------------------------------------
    with StageTimer(timings, "assign"):
        part_results = assign(part_results, projected, config)

    # -------------------------------------------------------------------------
    # Stage 11: Build RunSummary
    # -------------------------------------------------------------------------
    with StageTimer(timings, "build_summary"):
        n_present = sum(1 for r in part_results if r.status == "present")
        n_missing = sum(1 for r in part_results if r.status == "missing")
        n_uncertain = sum(1 for r in part_results if r.status == "uncertain")
        n_not_verifiable = sum(1 for r in part_results if r.status == "not_verifiable")
        total = len(part_results)

        if n_missing > 0:
            overall = "fail"
        elif n_uncertain > 0:
            overall = "needs_review"
        else:
            overall = "pass"

        summary = RunSummary(
            total=total,
            present=n_present,
            missing=n_missing,
            uncertain=n_uncertain,
            not_verifiable=n_not_verifiable,
            overall=overall,
        )

    # -------------------------------------------------------------------------
    # Stage 12: Build RunReport
    # -------------------------------------------------------------------------
    peak_vram = registry.peak_vram_mb()

    report = RunReport(
        case_id=inputs.case_id,
        photo=photo_path.name,
        alignment=alignment_info,
        summary=summary,
        parts=part_results,
        unexpected=[],
        timings_ms=timings,
        device=device,
        peak_vram_mb=peak_vram,
    )

    # -------------------------------------------------------------------------
    # Stage 13: Write outputs
    # -------------------------------------------------------------------------
    with StageTimer(timings, "write_outputs"):
        cad_img = cad_overlay(render_rgb, inventory, part_results)
        real_img = real_overlay(photo_rgb, part_results, projected)
        align_img = alignment_overlay(render_rgb, photo_rgb, H)
        write_report(
            report=report,
            cad_overlay_img=cad_img,
            real_overlay_img=real_img,
            alignment_overlay_img=align_img,
            out_dir=out_dir,
        )

    # Refresh timings in report after write stage is recorded
    report = report.model_copy(update={"timings_ms": dict(timings)})

    logger.info(
        "case=%s photo=%s overall=%s present=%d missing=%d uncertain=%d not_verifiable=%d",
        inputs.case_id,
        photo_path.name,
        overall,
        n_present,
        n_missing,
        n_uncertain,
        n_not_verifiable,
    )
    return report


# ---------------------------------------------------------------------------
# Private helpers used by _run_single_photo
# ---------------------------------------------------------------------------


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two 1-D float32 vectors."""
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-8 or nb < 1e-8:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _sigmoid(x: float, scale: float = 1.0) -> float:
    """Sigmoid with optional scale."""
    import math

    return 1.0 / (1.0 + math.exp(-scale * x))


def _box_iou(
    box1: tuple[int, int, int, int],
    box2: tuple[int, int, int, int],
) -> float:
    """IoU of two (x, y, w, h) boxes."""
    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2
    ix1 = max(x1, x2)
    iy1 = max(y1, y2)
    ix2 = min(x1 + w1, x2 + w2)
    iy2 = min(y1 + h1, y2 + h2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area1 = w1 * h1
    area2 = w2 * h2
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0.0


def _get_bg_mask(
    part: object,
    proj: object,
    all_projected: dict,
    inventory: object,
    real_image: np.ndarray,
) -> np.ndarray:
    """Return a background boolean mask for a small part's embedding.

    Mirrors the logic in verify/signals._extract_background_embedding but
    without calling the embedder (returns the mask only).

    Args:
        part: CadPart whose background we sample.
        proj: ProjectedPart for that part.
        all_projected: Dict of all projected parts.
        inventory: CadInventory with all part metadata.
        real_image: RGB photo (used only for shape).

    Returns:
        Boolean (H, W) mask suitable for _crop_to_mask.
    """
    real_h, real_w = real_image.shape[:2]
    fallback_bbox = proj.search_window_bbox  # type: ignore[attr-defined]

    small_exclusion = np.zeros((real_h, real_w), dtype=bool)
    for other_sv, other_proj in all_projected.items():
        if other_sv == proj.stencil_value:  # type: ignore[attr-defined]
            continue
        other_cad = next(
            (p for p in inventory.parts if p.stencil_value == other_sv),
            None,  # type: ignore[attr-defined]
        )
        if other_cad is not None and other_cad.role == "small" and other_proj.real_mask is not None:
            small_exclusion |= other_proj.real_mask

    bg_mask: np.ndarray | None = None
    if part.support_stencil is not None:  # type: ignore[attr-defined]
        support_proj = all_projected.get(part.support_stencil)  # type: ignore[attr-defined]
        if support_proj is not None and support_proj.real_mask is not None:
            candidate_bg = support_proj.real_mask & ~small_exclusion
            if candidate_bg.any():
                bg_mask = candidate_bg

    if bg_mask is None:
        sw_x, sw_y, sw_w, sw_h = fallback_bbox
        window_mask = np.zeros((real_h, real_w), dtype=bool)
        window_mask[sw_y : sw_y + sw_h, sw_x : sw_x + sw_w] = True
        pm = (
            proj.real_mask if proj.real_mask is not None else np.zeros((real_h, real_w), dtype=bool)
        )  # type: ignore[attr-defined]
        ring_mask = window_mask & ~small_exclusion & ~pm
        if ring_mask.any():
            bg_mask = ring_mask

    if bg_mask is None or not bg_mask.any():
        # Return a full neutral crop mask (all False → _crop_to_mask uses fallback)
        return np.zeros((real_h, real_w), dtype=bool)

    return bg_mask


def run_case(
    case_dir: Path,
    photo_path: Path | None = None,
    device: str = "auto",
    out_dir: Path | None = None,
    config_path: Path | None = None,
) -> RunReport | list[RunReport]:
    """Run the full pipeline for one or all photos in a case directory.

    When photo_path is None, all photos in case_dir/real/ are processed
    sequentially and a list of RunReport objects is returned.

    Args:
        case_dir: Root directory of the case.
        photo_path: Specific photo to process, or None to process all.
        device: 'auto', 'cuda', or 'cpu'.
        out_dir: Base output directory. Defaults to <workspace>/outputs.
        config_path: Optional path to a custom config YAML.

    Returns:
        A single RunReport if photo_path is specified, else list[RunReport].

    Raises:
        CadSightError: On any pipeline failure.
    """
    resolved_device = _resolve_device(device)

    workspace_root = Path(__file__).parent.parent.parent

    if out_dir is None:
        out_dir = workspace_root / "outputs"

    case_dir = case_dir.resolve()
    case_id = case_dir.name

    if photo_path is not None:
        photo_stem = photo_path.stem
        photo_out = out_dir / case_id / photo_stem
        return _run_single_photo(
            case_dir=case_dir,
            photo_path=photo_path,
            device=resolved_device,
            out_dir=photo_out,
            config_path=config_path,
        )

    # Run all photos
    _image_suffixes = {".png", ".jpg", ".jpeg"}
    real_dir = case_dir / "real"
    photos = sorted(p for p in real_dir.iterdir() if p.suffix.lower() in _image_suffixes)

    reports: list[RunReport] = []
    for ph in photos:
        photo_out = out_dir / case_id / ph.stem
        report = _run_single_photo(
            case_dir=case_dir,
            photo_path=ph,
            device=resolved_device,
            out_dir=photo_out,
            config_path=config_path,
        )
        reports.append(report)

    return reports
