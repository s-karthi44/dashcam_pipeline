"""Probability calibration via Platt scaling and Isotonic Regression (PRD Section 19)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss

from src.utils.io import ensure_dir

CALIBRATION_METHODS = ("platt", "isotonic")


class ProbabilityCalibrator:
    """Calibrate raw classifier probabilities on validation data."""

    def __init__(self, method: str = "platt") -> None:
        if method not in CALIBRATION_METHODS:
            raise ValueError(f"Unknown calibration method '{method}'. Choose from: {CALIBRATION_METHODS}")
        self.method = method
        self._model: Any = None

    def fit(self, probs: np.ndarray, y_true: np.ndarray) -> "ProbabilityCalibrator":
        p = np.asarray(probs, dtype=np.float64).reshape(-1)
        y = np.asarray(y_true, dtype=np.int64).reshape(-1)
        if len(p) != len(y) or len(p) == 0:
            raise ValueError("probs and y_true must be non-empty and have equal length.")
        if len(np.unique(y)) < 2:
            raise ValueError("Calibration requires at least 2 classes in validation labels.")

        if self.method == "platt":
            eps = 1e-6
            logits = np.log(np.clip(p, eps, 1.0 - eps) / (1.0 - np.clip(p, eps, 1.0 - eps)))
            lr = LogisticRegression(C=1.0, solver="lbfgs")
            lr.fit(logits.reshape(-1, 1), y)
            self._model = lr
        else:
            iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
            iso.fit(p, y)
            self._model = iso
        return self

    def transform(self, probs: np.ndarray) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("Calibrator must be fitted before transform().")
        p = np.asarray(probs, dtype=np.float64).reshape(-1)
        if self.method == "platt":
            eps = 1e-6
            logits = np.log(np.clip(p, eps, 1.0 - eps) / (1.0 - np.clip(p, eps, 1.0 - eps)))
            cal = self._model.predict_proba(logits.reshape(-1, 1))[:, 1]
        else:
            cal = self._model.predict(p)
        return np.clip(cal, 0.0, 1.0).astype(np.float64)

    def save(self, out_path: str | Path) -> Path:
        p = Path(out_path)
        ensure_dir(p.parent)
        joblib.dump({"method": self.method, "model": self._model}, p)
        return p

    @classmethod
    def load(cls, path: str | Path) -> "ProbabilityCalibrator":
        payload = joblib.load(path)
        obj = cls(method=payload["method"])
        obj._model = payload["model"]
        return obj


def select_best_calibrator(
    probs_val: np.ndarray,
    y_val: np.ndarray,
) -> tuple[ProbabilityCalibrator, dict[str, float]]:
    """Evaluate Platt scaling vs Isotonic regression on validation data and return the lower-Brier winner."""
    scores: dict[str, float] = {}
    fitted: dict[str, ProbabilityCalibrator] = {}

    y_arr = np.asarray(y_val, dtype=np.int64).reshape(-1)
    for method in CALIBRATION_METHODS:
        cal = ProbabilityCalibrator(method=method).fit(probs_val, y_arr)
        cal_p = cal.transform(probs_val)
        scores[method] = round(float(brier_score_loss(y_arr, cal_p)), 6)
        fitted[method] = cal

    best_method = min(scores, key=scores.get)
    return fitted[best_method], scores
