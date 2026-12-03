"""Calibrated 0-100 risk score and observable evidence extraction (PRD Section 18 & 33)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.behaviour.primitives import extract_evidence_tags

EVIDENCE_LABELS = {
    "approach": "approaching_vehicle",
    "retreat": "retreating_from_vehicle",
    "prolonged_stay": "long_vehicle_dwell",
    "repeated_approach_retreat": "repeated_approach",
    "movement_around_vehicle": "movement_around_vehicle",
    "reaching_toward_vehicle": "hand_vehicle_proximity",
    "stopping_near_vehicle": "stopping_near_vehicle",
    "leaving_after_interaction": "leaving_after_interaction",
}

RISK_NOTICE = "Suspicious behaviour risk — human review required"


def risk_level_from_score(score: float) -> str:
    """Map a 0-100 risk score to PRD Section 18 conceptual risk levels."""
    s = float(np.clip(score, 0.0, 100.0))
    if s <= 30.0:
        return "Normal"
    if s <= 60.0:
        return "Unusual"
    if s <= 80.0:
        return "Suspicious"
    return "High-risk"


def compute_quality_factor(
    blur_score: float | None = None,
    det_confidence: float | None = None,
    pose_usable: float | None = None,
    min_blur: float = 30.0,
) -> float:
    """Compute a bounded [0.6, 1.0] signal-quality multiplier (never drops below 0.6)."""
    factor = 1.0
    if blur_score is not None and blur_score < min_blur:
        factor -= 0.15
    if det_confidence is not None and det_confidence < 0.40:
        factor -= 0.15
    if pose_usable is not None and pose_usable <= 0.0:
        factor -= 0.05
    return float(np.clip(factor, 0.6, 1.0))


def score_window(
    calibrated_prob: float,
    window_row: dict[str, Any] | pd.Series | None = None,
    evidence_weight: float = 0.15,
) -> dict[str, Any]:
    """Compute calibrated 0-100 risk score combining probability, observable evidence, and quality."""
    prob = float(np.clip(calibrated_prob, 0.0, 1.0))
    row = window_row if window_row is not None else {}

    raw_tags = extract_evidence_tags(row) if len(row) else []
    evidence = [EVIDENCE_LABELS.get(t, t) for t in raw_tags]

    # Small bounded observable-evidence bonus when multiple high-relevance cues co-occur
    high_cues = {"repeated_approach", "long_vehicle_dwell", "hand_vehicle_proximity", "movement_around_vehicle"}
    cue_hits = sum(1 for e in evidence if e in high_cues)
    evidence_boost = min(1.0, cue_hits / 3.0)

    def _get(key: str) -> float | None:
        val = row.get(key) if isinstance(row, dict) else getattr(row, key, None)
        return None if (val is None or pd.isna(val)) else float(val)

    q_factor = compute_quality_factor(
        blur_score=_get("qual_blur_score_mean"),
        det_confidence=_get("qual_confidence_mean"),
        pose_usable=_get("pose_pose_usable_mean"),
    )

    combined = ((1.0 - evidence_weight) * prob + evidence_weight * evidence_boost) * q_factor
    risk_score = round(float(np.clip(combined * 100.0, 0.0, 100.0)), 2)

    return {
        "risk_score": risk_score,
        "level": risk_level_from_score(risk_score),
        "calibrated_prob": round(prob, 4),
        "quality_factor": round(q_factor, 3),
        "evidence": evidence,
        "human_review_required": True,
        "notice": RISK_NOTICE,
    }


def score_windows_dataframe(
    windows_df: pd.DataFrame,
    calibrated_probs: np.ndarray,
    evidence_weight: float = 0.15,
) -> pd.DataFrame:
    """Attach calibrated risk_score, level, evidence, and notice columns to a windows DataFrame."""
    if len(windows_df) != len(calibrated_probs):
        raise ValueError("windows_df and calibrated_probs must have equal length.")

    out = windows_df.copy().reset_index(drop=True)
    scored = [
        score_window(float(p), out.iloc[i], evidence_weight=evidence_weight)
        for i, p in enumerate(calibrated_probs)
    ]
    out["calibrated_prob"] = [s["calibrated_prob"] for s in scored]
    out["risk_score"] = [s["risk_score"] for s in scored]
    out["risk_level"] = [s["level"] for s in scored]
    out["evidence"] = [s["evidence"] for s in scored]
    out["human_review_required"] = True
    out["notice"] = RISK_NOTICE
    return out
