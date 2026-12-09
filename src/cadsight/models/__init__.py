"""cadsight.models package.

Exports the model registry accessor and all model wrapper classes.
"""

from cadsight.models.dinov2_model import Dinov2Model
from cadsight.models.matcher_model import MatcherModel
from cadsight.models.owlv2_model import Owlv2Model
from cadsight.models.registry import ModelRegistry, get_registry
from cadsight.models.sam2_model import Sam2Model

__all__ = [
    "get_registry",
    "ModelRegistry",
    "Sam2Model",
    "Dinov2Model",
    "Owlv2Model",
    "MatcherModel",
]
