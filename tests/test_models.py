"""Unit tests for Phase 6 behaviour baselines, XceptionTime, and Cohen's kappa."""

from pathlib import Path

import numpy as np
import pandas as pd

from scripts.train_baselines import run_baseline_suite
from src.behaviour import (
    LightGBMBehaviourModel,
    RandomForestBehaviourModel,
    TabularBehaviourModel,
    XGBoostBehaviourModel,
    XceptionTimeTrainer,
    compute_inter_annotator_kappa,
)


def _synthetic_window_dataset(n_per_class: int = 18) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    sessions = ["sess_1", "sess_2", "sess_3", "sess_4", "sess_5"]
    rows = []
    for i in range(n_per_class * 2):
        is_susp = i >= n_per_class
        rows.append(
            {
                "track_id": i + 1,
                "window_start": 0,
                "window_end": 29,
                "session_id": sessions[i % len(sessions)],
                "location_id": f"loc_{i % 3}",
                "actor_id": f"actor_{i % 4}",
                "label": "suspicious_associated" if is_susp else "normal",
                "traj_speed_mean": float(rng.normal(45.0 if is_susp else 15.0, 4.0)),
                "traj_dwell_time_max": float(rng.normal(6.0 if is_susp else 1.0, 0.8)),
                "qual_blur_score_mean": float(rng.normal(60.0, 5.0)),
                "inter_person_vehicle_distance_min": float(rng.normal(12.0 if is_susp else 120.0, 5.0)),
                "pose_arm_extension_max": float(rng.normal(0.38 if is_susp else 0.12, 0.04)),
                "prim_repeated_approach_retreat": int(is_susp),
            }
        )
    return pd.DataFrame(rows)


def test_tabular_baselines_fit_save_load_and_suite(tmp_path: Path) -> None:
    df = _synthetic_window_dataset()
    cols = [
        "traj_speed_mean",
        "traj_dwell_time_max",
        "qual_blur_score_mean",
        "inter_person_vehicle_distance_min",
        "pose_arm_extension_max",
        "prim_repeated_approach_retreat",
    ]

    for cls in (RandomForestBehaviourModel, XGBoostBehaviourModel, LightGBMBehaviourModel):
        model = cls(n_estimators=20)
        model.fit(df, cols)
        probs = model.predict_proba(df)
        assert probs.shape == (len(df), 2)
        assert np.all((probs >= 0.0) & (probs <= 1.0))

        ckpt, meta = model.save(tmp_path / f"{cls.model_name}.joblib")
        assert ckpt.exists() and meta.exists()
        reloaded = TabularBehaviourModel.load(ckpt)
        assert np.allclose(reloaded.predict_proba(df), probs, atol=1e-5)

    res_df = run_baseline_suite(
        features_df=df,
        out_dir=tmp_path / "suite",
        feature_sets=["trajectory_only", "full"],
        models=["random_forest", "xgboost", "lightgbm"],
    )
    assert len(res_df) == 6
    assert (tmp_path / "suite" / "baseline_comparison.csv").exists()
    assert (tmp_path / "suite" / "baseline_comparison.json").exists()


def test_xceptiontime_fit_predict_save_load(tmp_path: Path) -> None:
    rng = np.random.default_rng(11)
    X = rng.normal(size=(24, 6, 30)).astype(np.float32)
    y = np.array([0] * 12 + [1] * 12, dtype=np.int64)
    X[12:, 0, :] += 2.0

    trainer = XceptionTimeTrainer(
        in_channels=6,
        num_classes=2,
        class_names=["normal", "suspicious_associated"],
        nf=8,
        num_blocks=1,
        device="cpu",
    )
    hist = trainer.fit(X[:18], y[:18], X[18:], y[18:], epochs=3, batch_size=8)
    assert len(hist) == 3

    probs = trainer.predict_proba(X[18:])
    assert probs.shape == (6, 2)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-4)

    ckpt, meta = trainer.save(tmp_path / "xceptiontime.pt")
    assert ckpt.exists() and meta.exists()
    reloaded = XceptionTimeTrainer.load(ckpt, device="cpu")
    assert np.allclose(reloaded.predict_proba(X[18:]), probs, atol=1e-5)


def test_inter_annotator_cohens_kappa() -> None:
    a = ["normal", "normal", "suspicious_associated", "hard_negative"]
    b = ["normal", "normal", "suspicious_associated", "hard_negative"]
    assert np.isclose(compute_inter_annotator_kappa(a, b), 1.0)
    b2 = ["normal", "suspicious_associated", "suspicious_associated", "hard_negative"]
    assert compute_inter_annotator_kappa(a, b2) < 1.0
