"""GPU inference tests for all model wrappers.

All tests require CUDA and are skipped when it is unavailable.
They load real models and run minimal inference to verify shapes and types.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("torch")

import torch  # noqa: E402

pytestmark = pytest.mark.gpu

if not torch.cuda.is_available():
    pytest.skip("CUDA not available", allow_module_level=True)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_rgb(h: int = 100, w: int = 100) -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.integers(0, 256, (h, w, 3), dtype=np.uint8)


def _make_gray(h: int = 200, w: int = 200) -> np.ndarray:
    rng = np.random.default_rng(1)
    return rng.integers(0, 256, (h, w), dtype=np.uint8)


# ---------------------------------------------------------------------------
# Individual model tests
# ---------------------------------------------------------------------------


def test_sam2_box_predict() -> None:
    """Sam2Model.predict_box returns a bool (H, W) mask with some True pixels."""
    from cadsight.models.sam2_model import Sam2Model

    image = _make_rgb(100, 100)
    model = Sam2Model.load(device="cuda", dtype=torch.float16)
    mask = model.predict_box(image, box_xyxy=(10.0, 10.0, 90.0, 90.0))
    assert mask.dtype == bool
    assert mask.shape == (100, 100)
    assert mask.any(), "Expected some True pixels in the predicted mask"
    del model
    torch.cuda.empty_cache()


def test_sam2_point_predict() -> None:
    """Sam2Model.predict_point returns a bool (H, W) mask."""
    from cadsight.models.sam2_model import Sam2Model

    image = _make_rgb(100, 100)
    model = Sam2Model.load(device="cuda", dtype=torch.float16)
    mask = model.predict_point(image, point_xy=(50.0, 50.0), label=1)
    assert mask.dtype == bool
    assert mask.shape == (100, 100)
    del model
    torch.cuda.empty_cache()


def test_dinov2_embed() -> None:
    """Dinov2Model.embed returns (3, 1536) float32 with unit-norm rows."""
    from cadsight.models.dinov2_model import Dinov2Model

    crops = [_make_rgb(64, 64) for _ in range(3)]
    model = Dinov2Model.load(device="cuda", dtype=torch.float16)
    embeddings = model.embed(crops)
    assert embeddings.shape == (3, 1536)
    assert embeddings.dtype == np.float32
    norms = np.linalg.norm(embeddings, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-3), f"L2 norms not ~1: {norms}"
    del model
    torch.cuda.empty_cache()


def test_owlv2_detect() -> None:
    """Owlv2Model.detect returns a list (possibly empty) of detection dicts."""
    from cadsight.config import get_config
    from cadsight.models.owlv2_model import Owlv2Model

    cfg = get_config()
    image = _make_rgb(300, 300)
    model = Owlv2Model.load(device="cuda", dtype=torch.float16)
    results = model.detect(image, texts=cfg.detect.prompts, score_threshold=0.05)
    assert isinstance(results, list)
    for det in results:
        assert "box_xyxy" in det
        assert "score" in det
        assert "label" in det
    del model
    torch.cuda.empty_cache()


def test_matcher_match() -> None:
    """MatcherModel.match returns a dict with the required keys."""
    from cadsight.models.matcher_model import MatcherModel

    img0 = _make_gray(200, 200)
    img1 = _make_gray(200, 200)
    model = MatcherModel.load(device="cuda", dtype=torch.float16)
    result = model.match(img0, img1)
    assert "keypoints0" in result
    assert "keypoints1" in result
    assert "matches" in result
    assert "scores" in result
    assert result["keypoints0"].ndim == 2 and result["keypoints0"].shape[1] == 2
    assert result["keypoints1"].ndim == 2 and result["keypoints1"].shape[1] == 2
    del model
    torch.cuda.empty_cache()


def test_all_models_vram() -> None:
    """Loading all 4 models sequentially and running minimal inference stays under 5 GB."""
    from cadsight.models.registry import get_registry

    registry = get_registry()
    registry.reset_peak_vram()

    image_rgb = _make_rgb(100, 100)
    image_gray = _make_gray(200, 200)

    cfg_import = __import__("cadsight.config", fromlist=["get_config"])
    cfg = cfg_import.get_config()

    # SAM2
    sam = registry.get("sam2")
    sam.predict_box(image_rgb, (10.0, 10.0, 90.0, 90.0))

    # DINOv2
    dino = registry.get("dinov2")
    dino.embed([image_rgb])

    # OWLv2
    owl = registry.get("owlv2")
    owl.detect(image_rgb, texts=cfg.detect.prompts, score_threshold=0.05)

    # Matcher
    matcher = registry.get("matcher")
    matcher.match(image_gray, image_gray)

    registry.release_all()

    peak = registry.peak_vram_mb()
    assert peak is not None
    assert peak < 5000, f"Peak VRAM {peak:.1f} MB exceeds 5000 MB limit"


def test_oom_retry() -> None:
    """run_with_oom_retry halves batch_size on OOM and succeeds on retry."""
    from cadsight.utils.gpu import run_with_oom_retry

    call_log: list[int] = []

    def mock_fn(*args: object, batch_size: int, **kwargs: object) -> str:
        call_log.append(batch_size)
        if batch_size >= 16:
            raise torch.cuda.OutOfMemoryError("out of memory (mocked)")
        return "ok"

    result = run_with_oom_retry(mock_fn, batch_size=32)
    assert result == "ok"
    assert len(call_log) >= 2, "Expected at least two calls (OOM + retry)"
    # Batch size must have been halved.
    assert call_log[-1] < call_log[0], "batch_size should decrease on retry"
