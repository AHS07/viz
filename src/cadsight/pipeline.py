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
    manual_box: tuple[float, float, float, float] | None = None,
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
        _box_iou,
        _compute_shape_signal,
        _cosine_sim,
        _crop_to_mask,
        _sigmoid,
        calibrate_detect_score,
        extract_clean_bg_crop,
    )
    from cadsight.viz.overlays import alignment_overlay, cad_overlay, real_overlay

    config = load_config(config_path) if config_path is not None else get_config()

    timings: dict[str, float] = {}
    registry = get_registry()
    registry.set_device(device)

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
        if manual_box is not None:
            from cadsight.real.assembly import AssemblyLocaliser

            real_sil = AssemblyLocaliser().localise_from_box(photo_rgb, manual_box, config)
        else:
            real_sil, _real_box = localise_assembly(photo_rgb, inventory.silhouette, config)

    # -------------------------------------------------------------------------
    # Stage 5: Align
    # -------------------------------------------------------------------------
    with StageTimer(timings, "fit_layout"):
        H_init, method, conf = fit_layout(inventory.silhouette, real_sil, config)

    with StageTimer(timings, "refine"):
        if config.align.use_refinement:
            init_conf = conf
            H, conf = refine_with_lightglue(
                H_init,
                render_rgb,
                photo_rgb,
                inventory.silhouette,
                real_sil,
                config,
            )
            if conf > init_conf:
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
    # Stage 7: Project parts + OWLv2 detection + SAM2 candidates
    # -------------------------------------------------------------------------
    with StageTimer(timings, "project_parts"):
        projected = project_parts(inventory, H, photo_rgb.shape[:2], conf, config)

    with StageTimer(timings, "owlv2_detect"):
        owlv2 = registry.get("owlv2")
        whole_image_detections = owlv2.detect(
            photo_rgb, config.detect.prompts, score_threshold=0.05
        )

    candidate_source = SAM2CandidateSource()
    all_candidates: dict[int, list[np.ndarray]] = {}

    with StageTimer(timings, "get_candidates"):
        part_role: dict[int, str] = {p.stencil_value: p.role for p in inventory.parts}
        part_area: dict[int, int] = {p.stencil_value: p.area_px for p in inventory.parts}
        sil_area = max(1, inventory.silhouette_area_px)

        sam_centroids: dict[int, tuple[float, float]] = {}
        sam_windows: dict[int, tuple[int, int, int, int]] = {}
        sam_boxes: dict[int, list[tuple[float, float, float, float]]] = {}
        for sv, proj in projected.items():
            if part_role.get(sv) == "large":
                all_candidates[sv] = [real_sil]
                if part_area.get(sv, 0) < 0.70 * sil_area:
                    sam_centroids[sv] = proj.real_centroid
            else:
                sam_centroids[sv] = proj.real_centroid
                sam_windows[sv] = proj.search_window_bbox
                proj_area = max(1, int(proj.real_mask.sum())) if proj.real_mask is not None else 1
                matching_boxes: list[tuple[float, float, float, float]] = []
                for det in sorted(whole_image_detections, key=lambda d: d["score"], reverse=True):
                    x1, y1, x2, y2 = det["box_xyxy"]
                    da = max(0.0, float(x2 - x1)) * max(0.0, float(y2 - y1))
                    if 0.2 * proj_area <= da <= 4.0 * proj_area:
                        det_xywh = (int(x1), int(y1), int(x2 - x1), int(y2 - y1))
                        if _box_iou(proj.search_window_bbox, det_xywh) > 0.1:
                            matching_boxes.append((float(x1), float(y1), float(x2), float(y2)))
                            if len(matching_boxes) >= 2:
                                break
                if matching_boxes:
                    sam_boxes[sv] = matching_boxes

        # Encode image once; predict all parts without re-encoding
        if sam_centroids:
            batched = candidate_source.get_all_candidates_batched(
                photo_rgb,
                sam_centroids,
                search_windows=sam_windows,
                prompt_boxes=sam_boxes,
            )
            for sv, masks in batched.items():
                if sv in all_candidates:
                    all_candidates[sv].extend(masks)
                else:
                    all_candidates[sv] = masks

    # -------------------------------------------------------------------------
    # Stage 8: Compute shape signal + best mask (no model needed)
    #          Then batch all DINOv2 crops in one pass.
    # -------------------------------------------------------------------------
    with StageTimer(timings, "shape_signals"):
        best_masks: dict[int, np.ndarray | None] = {}
        shape_scores: dict[int, float] = {}
        support_map = {p.stencil_value: p.support_stencil for p in visible_parts}
        role_map = {p.stencil_value: p.role for p in visible_parts}

        # Build effective masks for small parts that support child small parts
        # (e.g. a washer beneath a bolt segments as the full washer+bolt disc).
        children_by_parent: dict[int, list[int]] = {}
        for p in visible_parts:
            if p.role == "small" and p.support_stencil is not None:
                children_by_parent.setdefault(p.support_stencil, []).append(p.stencil_value)

        # Precompute small-part projected bounding rects for fast occlusion check
        small_proj_boxes: dict[int, tuple[int, int, int, int]] = {}
        for sv, pr in projected.items():
            if role_map.get(sv) == "small" and pr.real_mask is not None and pr.real_mask.any():
                bx, by, bw, bh = cv2.boundingRect(pr.real_mask.astype(np.uint8))
                small_proj_boxes[sv] = (bx, by, bx + bw, by + bh)

        for part in visible_parts:
            sv = part.stencil_value
            if sv not in projected:
                best_masks[sv] = None
                shape_scores[sv] = 0.0
                continue
            proj = projected[sv]
            candidates = all_candidates.get(sv, [])

            eff_mask: np.ndarray | None = None
            if part.role == "small" and sv in children_by_parent and proj.real_mask is not None:
                combined = proj.real_mask.copy()
                for child_sv in children_by_parent[sv]:
                    child_proj = projected.get(child_sv)
                    if child_proj is not None and child_proj.real_mask is not None:
                        combined |= child_proj.real_mask
                eff_mask = combined

            s_shape, best_mask = _compute_shape_signal(candidates, proj, effective_mask=eff_mask)

            # Occlusion penalty: only against OTHER small parts that do NOT sit on `part`,
            # and only when `best_mask` covers more of `other_sv` than of `part` itself.
            if best_mask is not None and part.role == "small":
                bx, by, bw, bh = cv2.boundingRect(best_mask.astype(np.uint8))
                bx2, by2 = bx + bw, by + bh
                best_area = int(best_mask[by:by2, bx:bx2].sum()) if bw > 0 and bh > 0 else 0
                if best_area > 0:
                    self_inter = 0
                    if proj.real_mask is not None:
                        self_inter = int(
                            np.logical_and(
                                best_mask[by:by2, bx:bx2], proj.real_mask[by:by2, bx:bx2]
                            ).sum()
                        )
                    for other_sv, (ox1, oy1, ox2, oy2) in small_proj_boxes.items():
                        if other_sv == sv or support_map.get(other_sv) == sv:
                            continue
                        ix1, iy1 = max(bx, ox1), max(by, oy1)
                        ix2, iy2 = min(bx2, ox2), min(by2, oy2)
                        if ix2 <= ix1 or iy2 <= iy1:
                            continue
                        other_mask = projected[other_sv].real_mask
                        if other_mask is None:
                            continue
                        intersection = int(
                            np.logical_and(
                                best_mask[iy1:iy2, ix1:ix2], other_mask[iy1:iy2, ix1:ix2]
                            ).sum()
                        )
                        overlap_frac = intersection / best_area
                        if intersection > self_inter and overlap_frac > 0.4:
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

            # Real crop: if this part supports child small parts (e.g. washer under bolt)
            # AND the child itself appears geometrically present (shape >= 0.60), mask out
            # the child pixels with neutral grey (127) to match CAD reference_crop.
            bm = best_masks.get(sv)
            fallback_bbox = proj.search_window_bbox
            crop_img_src = photo_rgb
            if bm is not None and sv in children_by_parent:
                child_union = np.zeros(photo_rgb.shape[:2], dtype=bool)
                for c_sv in children_by_parent[sv]:
                    if shape_scores.get(c_sv, 0.0) < 0.60:
                        continue
                    c_mask = best_masks.get(c_sv)
                    if c_mask is not None:
                        child_union |= c_mask
                if child_union.any():
                    crop_img_src = photo_rgb.copy()
                    crop_img_src[child_union] = 127
            if bm is not None:
                rc = _crop_to_mask(crop_img_src, bm, fallback_bbox)
            else:
                rc = _crop_to_mask(
                    crop_img_src, np.zeros(photo_rgb.shape[:2], dtype=bool), fallback_bbox
                )
            real_crops.append(rc)

            # CAD reference crop (already 224×224)
            cad_ref_crops.append(
                part.reference_crop
                if part.reference_crop is not None
                else np.full((224, 224, 3), 127, dtype=np.uint8)
            )

            # Clean background crop (inscribed support-surface patch without foreground hole)
            bg_crop_img = extract_clean_bg_crop(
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

            # s_detect from precomputed whole-image detections (globally calibrated)
            sw = proj.search_window_bbox
            proj_area = max(1, int(proj.real_mask.sum())) if proj.real_mask is not None else 1
            raw_detect = 0.0
            for det in whole_image_detections:
                x1, y1, x2, y2 = det["box_xyxy"]
                det_w = max(0, int(x2 - x1))
                det_h = max(0, int(y2 - y1))
                if det_w * det_h > 8 * proj_area:
                    continue
                det_xywh = (int(x1), int(y1), det_w, det_h)
                iou = _box_iou(sw, det_xywh)
                if iou > 0.1:
                    raw_detect = max(raw_detect, float(det["score"]))
            s_detect = calibrate_detect_score(raw_detect)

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


def _get_bg_mask(
    part: object,
    proj: object,
    all_projected: dict,
    inventory: object,
    real_image: np.ndarray,
) -> np.ndarray:
    """Return a local background boolean mask for a small part's embedding.

    Restricts sampling to an expanded local window around the part, excludes all
    small-part projected masks (including the part itself), and prefers pixels on
    the support surface (or its parent support surface for nested small parts).

    Args:
        part: CadPart whose background we sample.
        proj: ProjectedPart for that part.
        all_projected: Dict of all projected parts.
        inventory: CadInventory with all part metadata.
        real_image: RGB photo (used only for shape).

    Returns:
        Boolean (H, W) mask suitable for _crop_to_mask(..., mask_fill=True).
    """
    real_h, real_w = real_image.shape[:2]
    fallback_bbox = proj.search_window_bbox  # type: ignore[attr-defined]
    sw_x, sw_y, sw_w, sw_h = fallback_bbox

    # Expand search window slightly (1.5x) so large small-parts still have a clean local ring
    pad_x = max(8, sw_w // 4)
    pad_y = max(8, sw_h // 4)
    lx1 = max(0, sw_x - pad_x)
    ly1 = max(0, sw_y - pad_y)
    lx2 = min(real_w, sw_x + sw_w + pad_x)
    ly2 = min(real_h, sw_y + sw_h + pad_y)
    local_window = np.zeros((real_h, real_w), dtype=bool)
    local_window[ly1:ly2, lx1:lx2] = True

    parts_by_sv = {p.stencil_value: p for p in inventory.parts}  # type: ignore[attr-defined]

    small_exclusion = np.zeros((real_h, real_w), dtype=bool)
    for other_sv, other_proj in all_projected.items():
        other_cad = parts_by_sv.get(other_sv)
        if other_cad is not None and other_cad.role == "small" and other_proj.real_mask is not None:
            small_exclusion |= other_proj.real_mask
    if proj.real_mask is not None:  # type: ignore[attr-defined]
        small_exclusion |= proj.real_mask  # type: ignore[attr-defined]

    # Resolve support surface; if support is itself a small part, step up one level
    support_sv = part.support_stencil  # type: ignore[attr-defined]
    if support_sv is not None:
        sup_part = parts_by_sv.get(support_sv)
        if (
            sup_part is not None
            and sup_part.role == "small"
            and sup_part.support_stencil is not None
        ):
            support_sv = sup_part.support_stencil

    bg_mask: np.ndarray | None = None
    if support_sv is not None:
        support_proj = all_projected.get(support_sv)
        if support_proj is not None and support_proj.real_mask is not None:
            candidate_bg = local_window & support_proj.real_mask & ~small_exclusion
            if candidate_bg.any():
                bg_mask = candidate_bg

    if bg_mask is None:
        ring_mask = local_window & ~small_exclusion
        if ring_mask.any():
            bg_mask = ring_mask

    if bg_mask is None or not bg_mask.any():
        return np.zeros((real_h, real_w), dtype=bool)

    return bg_mask


def run_case(
    case_dir: Path,
    photo_path: Path | None = None,
    device: str = "auto",
    out_dir: Path | None = None,
    config_path: Path | None = None,
    manual_box: tuple[float, float, float, float] | None = None,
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
            manual_box=manual_box,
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
            manual_box=manual_box,
        )
        reports.append(report)

    return reports
