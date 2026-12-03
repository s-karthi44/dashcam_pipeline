"""Shared tabular behaviour classifier wrapper, checkpoint metadata I/O, and evaluation metrics."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import LabelEncoder

from src.utils.io import ensure_dir, write_json


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    class_names: list[str],
    positive_label: str = "suspicious_associated",
) -> dict[str, Any]:
    """Compute PRD Section 29 behaviour classification metrics."""
    y_true_arr = np.asarray(y_true)
    y_pred_idx = np.argmax(y_prob, axis=1)

    if len(class_names) == 2:
        pos_idx = class_names.index(positive_label) if positive_label in class_names else 1
        y_bin = (y_true_arr == pos_idx).astype(int)
        p_pos = y_prob[:, pos_idx]
        y_hat = (y_pred_idx == pos_idx).astype(int)

        precision = float(precision_score(y_bin, y_hat, zero_division=0))
        recall = float(recall_score(y_bin, y_hat, zero_division=0))
        f1 = float(f1_score(y_bin, y_hat, zero_division=0))
        cm = confusion_matrix(y_bin, y_hat, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()
        fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
        fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0
        pr_auc = (
            float(average_precision_score(y_bin, p_pos))
            if len(np.unique(y_bin)) > 1
            else None
        )
        roc_auc = (
            float(roc_auc_score(y_bin, p_pos))
            if len(np.unique(y_bin)) > 1
            else None
        )
    else:
        precision = float(precision_score(y_true_arr, y_pred_idx, average="macro", zero_division=0))
        recall = float(recall_score(y_true_arr, y_pred_idx, average="macro", zero_division=0))
        f1 = float(f1_score(y_true_arr, y_pred_idx, average="macro", zero_division=0))
        cm = confusion_matrix(y_true_arr, y_pred_idx, labels=list(range(len(class_names))))
        fpr = None
        fnr = None
        pr_auc = None
        try:
            roc_auc = float(roc_auc_score(y_true_arr, y_prob, multi_class="ovr"))
        except ValueError:
            roc_auc = None

    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "pr_auc": round(pr_auc, 4) if pr_auc is not None else None,
        "roc_auc": round(roc_auc, 4) if roc_auc is not None else None,
        "fpr": round(fpr, 4) if fpr is not None else None,
        "fnr": round(fnr, 4) if fnr is not None else None,
        "confusion_matrix": cm.tolist(),
        "class_names": class_names,
    }


def compute_inter_annotator_kappa(labels_a: list[Any] | np.ndarray, labels_b: list[Any] | np.ndarray) -> float:
    """Compute Cohen's kappa agreement on a dual-annotated subset (PRD Section 13)."""
    if len(labels_a) != len(labels_b) or len(labels_a) == 0:
        raise ValueError("Annotator label lists must be non-empty and have equal length.")
    return float(cohen_kappa_score(labels_a, labels_b))


class TabularBehaviourModel:
    """Base wrapper for sklearn-compatible tabular behaviour models."""

    model_name: str = "tabular_base"

    def __init__(self, estimator: Any, params: dict[str, Any] | None = None) -> None:
        self.estimator = estimator
        self.params = params or {}
        self.label_encoder = LabelEncoder()
        self.feature_columns: list[str] = []
        self.class_names: list[str] = []

    def fit(
        self,
        df: pd.DataFrame,
        feature_columns: list[str],
        label_col: str = "label",
    ) -> "TabularBehaviourModel":
        if df.empty:
            raise ValueError("Training DataFrame is empty.")
        if not feature_columns:
            raise ValueError("feature_columns cannot be empty.")

        self.feature_columns = list(feature_columns)
        X = df[self.feature_columns].to_numpy(dtype=np.float32)
        y_raw = df[label_col].astype(str).to_numpy()
        y = self.label_encoder.fit_transform(y_raw)
        self.class_names = self.label_encoder.classes_.tolist()
        self.estimator.fit(X, y)
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        if not self.feature_columns:
            raise RuntimeError("Model has not been fitted yet.")
        X = df[self.feature_columns].to_numpy(dtype=np.float32)
        return np.asarray(self.estimator.predict_proba(X), dtype=np.float32)

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        probs = self.predict_proba(df)
        idx = np.argmax(probs, axis=1)
        return self.label_encoder.inverse_transform(idx)

    def evaluate(
        self,
        df: pd.DataFrame,
        label_col: str = "label",
        positive_label: str = "suspicious_associated",
    ) -> dict[str, Any]:
        y_true = self.label_encoder.transform(df[label_col].astype(str).to_numpy())
        probs = self.predict_proba(df)
        return compute_classification_metrics(
            y_true=y_true,
            y_prob=probs,
            class_names=self.class_names,
            positive_label=positive_label,
        )

    def save(
        self,
        out_path: str | Path,
        extra_metadata: dict[str, Any] | None = None,
    ) -> tuple[Path, Path]:
        """Save model checkpoint (.joblib) plus companion metadata JSON (PRD Section 34)."""
        model_path = Path(out_path)
        ensure_dir(model_path.parent)
        payload = {
            "model_name": self.model_name,
            "estimator": self.estimator,
            "label_encoder": self.label_encoder,
            "feature_columns": self.feature_columns,
            "class_names": self.class_names,
            "params": self.params,
        }
        joblib.dump(payload, model_path)

        meta_path = model_path.with_suffix(".meta.json")
        meta = {
            "model_name": self.model_name,
            "saved_at_utc": datetime.now(timezone.utc).isoformat(),
            "feature_count": len(self.feature_columns),
            "feature_columns": self.feature_columns,
            "class_names": self.class_names,
            "params": self.params,
            **(extra_metadata or {}),
        }
        write_json(meta_path, meta)
        return model_path, meta_path

    @classmethod
    def load(cls, model_path: str | Path) -> "TabularBehaviourModel":
        payload = joblib.load(model_path)
        obj = cls.__new__(cls)
        obj.model_name = payload["model_name"]
        obj.estimator = payload["estimator"]
        obj.label_encoder = payload["label_encoder"]
        obj.feature_columns = payload["feature_columns"]
        obj.class_names = payload["class_names"]
        obj.params = payload.get("params", {})
        return obj
