"""Behaviour primitives, temporal windowing, and classification models."""

from .lightgbm_model import LightGBMBehaviourModel
from .primitives import BEHAVIOUR_PRIMITIVES, compute_window_primitives, extract_evidence_tags
from .random_forest import RandomForestBehaviourModel
from .tabular_base import (
    TabularBehaviourModel,
    compute_classification_metrics,
    compute_inter_annotator_kappa,
)
from .windows import (
    FEATURE_SETS,
    build_sequence_tensor,
    generate_temporal_windows,
    get_feature_columns,
    merge_track_features,
    save_features_parquet,
    split_windows_by_group,
)
from .xceptiontime import XceptionTimeNet, XceptionTimeTrainer
from .xgboost_model import XGBoostBehaviourModel

__all__ = [
    "BEHAVIOUR_PRIMITIVES",
    "FEATURE_SETS",
    "LightGBMBehaviourModel",
    "RandomForestBehaviourModel",
    "TabularBehaviourModel",
    "XGBoostBehaviourModel",
    "XceptionTimeNet",
    "XceptionTimeTrainer",
    "build_sequence_tensor",
    "compute_classification_metrics",
    "compute_inter_annotator_kappa",
    "compute_window_primitives",
    "extract_evidence_tags",
    "generate_temporal_windows",
    "get_feature_columns",
    "merge_track_features",
    "save_features_parquet",
    "split_windows_by_group",
]
