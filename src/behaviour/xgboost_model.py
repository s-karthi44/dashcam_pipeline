"""XGBoost behaviour baseline (PRD Section 15 - Baseline 2)."""

from __future__ import annotations

from xgboost import XGBClassifier

from .tabular_base import TabularBehaviourModel


class XGBoostBehaviourModel(TabularBehaviourModel):
    """Gradient-boosted trees baseline using XGBoost."""

    model_name = "xgboost"

    def __init__(
        self,
        n_estimators: int = 200,
        max_depth: int = 5,
        learning_rate: float = 0.05,
        subsample: float = 0.85,
        colsample_bytree: float = 0.85,
        random_state: int = 42,
    ) -> None:
        params = {
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "learning_rate": learning_rate,
            "subsample": subsample,
            "colsample_bytree": colsample_bytree,
            "random_state": random_state,
            "eval_metric": "logloss",
        }
        super().__init__(
            estimator=XGBClassifier(**params, n_jobs=-1),
            params=params,
        )
