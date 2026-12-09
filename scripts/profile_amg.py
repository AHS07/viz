"""AMG profiling script.

Runs SAM2 automatic mask generation with points_per_side = 32, 16, 8
on case_01 real photo and records wall time and candidate count.
"""

from __future__ import annotations

import gc
import time
from pathlib import Path

import cv2
import torch

IMG_PATH = (
    Path(__file__).parent.parent / "data" / "cases" / "case_01" / "real" / "BG_00_TestImage.png"
)


def _run_one(model: object, img_rgb: object, pps: int, cfg: object) -> dict:
    """Run AMG for one points_per_side value and return timing + count."""
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator

    cfg.amg.points_per_side = pps
    torch.cuda.empty_cache()
    gc.collect()

    with torch.inference_mode():
        amg = SAM2AutomaticMaskGenerator(
            model=model._sam_model,  # type: ignore[attr-defined]
            points_per_side=pps,
            output_mode="binary_mask",
        )
        torch.cuda.synchronize()
        start = time.perf_counter()
        try:
            annotations = amg.generate(img_rgb)
            torch.cuda.synchronize()
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            count = len(annotations)
            status = "ok"
        except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
            if "out of memory" not in str(exc).lower():
                raise
            torch.cuda.synchronize()
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            count = -1
            status = "OOM"

    return {"pps": pps, "time_ms": elapsed_ms, "count": count, "status": status}


def main() -> None:
    img = cv2.imread(str(IMG_PATH))
    if img is None:
        print(f"Cannot read image: {IMG_PATH}")
        return
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    print(f"Image shape: {img_rgb.shape}")

    from cadsight.config import get_config
    from cadsight.models.sam2_model import Sam2Model

    print("Loading SAM2 ...")
    model = Sam2Model.load(device="cuda", dtype=torch.float16)

    cfg = get_config()
    cfg.amg.use_amg = True

    results = []
    for pps in [32, 16, 8]:
        print(f"  Testing points_per_side={pps} ...")
        r = _run_one(model, img_rgb, pps, cfg)
        results.append(r)
        if r["status"] == "ok":
            print(f"    -> {r['time_ms']:.0f}ms, {r['count']} candidates")
        else:
            print(f"    -> OOM after {r['time_ms']:.0f}ms")

    cfg.amg.use_amg = False
    cfg.amg.points_per_side = 16

    print()
    print("=== AMG PROFILING RESULTS ===")
    for r in results:
        if r["status"] == "ok":
            print(f"  pps={r['pps']}: {r['time_ms']:.0f}ms, {r['count']} masks")
        else:
            print(f"  pps={r['pps']}: OOM (not feasible)")


if __name__ == "__main__":
    main()
