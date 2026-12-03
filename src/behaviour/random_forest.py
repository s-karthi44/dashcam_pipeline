"""Random Forest behaviour baseline (PRD Section 15 - Baseline 1)."""

from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier

from .tabular_base import TabularBehaviourModel


class RandomForestBehaviourModel(TabularBehaviourModel):
    """Fast, interpretable Random Forest baseline on flat window features."""

    model_name = "random_forest"

    def __init__(
        self,
        n_estimators: int = 200,
        max_depth: int | None = None,
        min_samples_leaf: int = 2,
        random_state: int = 42,
    ) -> None:
        params = {
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "min_samples_leaf": min_samples_leaf,
            "random_state": random_state,
            "class_weight": "balanced",
        }
        super().__init__(
            estimator=RandomForestClassifier(**params, n_jobs=-1),
            params=params,
        )
