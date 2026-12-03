"""LightGBM behaviour baseline (PRD Section 15 - Baseline 3)."""

from __future__ import annotations

from lightgbm import LGBMClassifier

from .tabular_base import TabularBehaviourModel


class LightGBMBehaviourModel(TabularBehaviourModel):
    """Fast gradient-boosted trees baseline using LightGBM."""

    model_name = "lightgbm"

    def __init__(
        self,
        n_estimators: int = 200,
        num_leaves: int = 31,
        learning_rate: float = 0.05,
        subsample: float = 0.85,
        colsample_bytree: float = 0.85,
        random_state: int = 42,
    ) -> None:
        params = {
            "n_estimators": n_estimators,
            "num_leaves": num_leaves,
            "learning_rate": learning_rate,
            "subsample": subsample,
            "colsample_bytree": colsample_bytree,
            "random_state": random_state,
            "class_weight": "balanced",
            "verbose": -1,
        }
        super().__init__(
            estimator=LGBMClassifier(**params, n_jobs=-1),
            params=params,
        )
