"""Behavior analysis package — re-exports core contracts for backward compatibility."""

from mosaic.core import Dataset, register_feature, to_safe_name, from_safe_name
from . import feature_library, label_library, model_library, visualization_library


__all__ = [
    "Dataset",
    "register_feature",
    "to_safe_name",
    "from_safe_name",
    "feature_library",
    "label_library",
    "model_library",
    "visualization_library",
]
