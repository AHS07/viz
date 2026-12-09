"""Run AMG profiling for a single points_per_side value.

Usage: python scripts/profile_amg_single.py <points_per_side>
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import torch

IMG_PATH = (
    Path(__file__).parent.parent / "data" / "cases" / "case_01" / "real" / "BG_00_TestImage.png"
)


def main(pps: int) -> None:
    img = cv2.imread(str(IMG_PATH))
    if img is None:
        print(f"Cannot read: {IMG_PATH}")
        return
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator

    from cadsight.models.sam2_model import Sam2Model

    model = Sam2Model.load(device="cuda", dtype=torch.float16)
    torch.cuda.empty_cache()

    with torch.inference_mode():
        amg = SAM2AutomaticMaskGenerator(
            model=model._sam_model,
            points_per_side=pps,
            output_mode="binary_mask",
        )
        torch.cuda.synchronize()
        start = time.perf_counter()
        annotations = amg.generate(img_rgb)
        torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - start) * 1000.0

    print(f"RESULT pps={pps} time={elapsed_ms:.0f}ms count={len(annotations)}")


if __name__ == "__main__":
    pps = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    main(pps)
