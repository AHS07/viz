"""Load and expose the CADSight configuration as a typed Pydantic v2 model."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel

_DEFAULT_CONFIG_PATH = Path(__file__).parent.parent.parent / "configs" / "default.yaml"


class ModelsConfig(BaseModel):
    sam2: str
    dinov2: str
    owlv2: str
    matcher: str


class InventoryConfig(BaseModel):
    min_visible_px_ratio: float
    support_ring_px: int
    large_area_ratio: float
    cad_cluster_distance: float


class LocaliserConfig(BaseModel):
    prompts: list[str]
    min_silhouette_score: float


class AlignConfig(BaseModel):
    use_refinement: bool
    min_inliers: int
    min_corner_iou: float
    min_alignment_conf: float


class CandidatesConfig(BaseModel):
    search_window_scale: float
    min_area_ratio: float
    max_area_ratio: float


class FusionWeightsConfig(BaseModel):
    sibling: float
    shape: float
    detect: float
    cad: float


class FusionConfig(BaseModel):
    weights: FusionWeightsConfig
    present_threshold: float
    missing_threshold: float
    max_signal_gap: float
    min_alignment_conf: float
    cad_sigmoid_scale: float
    low_shape_gate: float
    low_cad_gate: float
    high_shape_low_cad_threshold: float


class DetectConfig(BaseModel):
    prompts: list[str]


class UnexpectedConfig(BaseModel):
    min_part_likeness: float


class AmgConfig(BaseModel):
    use_amg: bool
    points_per_side: int


class BenchmarkConfig(BaseModel):
    samples: int
    max_removed: int
    inpaint_method: str
    seed: int


class Config(BaseModel):
    model_config = {"arbitrary_types_allowed": True}

    device: str
    precision: str
    models: ModelsConfig
    inventory: InventoryConfig
    localiser: LocaliserConfig
    align: AlignConfig
    candidates: CandidatesConfig
    fusion: FusionConfig
    detect: DetectConfig
    unexpected: UnexpectedConfig
    amg: AmgConfig
    benchmark: BenchmarkConfig


def load_config(path: Path | None = None) -> Config:
    """Load configuration from a YAML file.

    Args:
        path: Path to a YAML config file. Defaults to configs/default.yaml.

    Returns:
        Parsed Config instance.
    """
    config_path = path if path is not None else _DEFAULT_CONFIG_PATH
    with config_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return Config.model_validate(raw)


_config: Config | None = None


def get_config() -> Config:
    """Return the singleton Config, loading it on first call."""
    global _config
    if _config is None:
        _config = load_config()
    return _config
