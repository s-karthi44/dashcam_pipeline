"""Unit tests for calibration, 0-100 risk score, hysteresis, and alerts (PRD Section 28)."""

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.alerts import AlertManager
from src.risk import (
    HysteresisController,
    ProbabilityCalibrator,
    evaluate_run_risk,
    risk_level_from_score,
    score_window,
    score_windows_dataframe,
    select_best_calibrator,
)


def test_calibration_platt_and_isotonic(tmp_path: Path) -> None:
    probs = np.array([0.05, 0.10, 0.20, 0.35, 0.65, 0.80, 0.90, 0.95])
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])

    best_cal, scores = select_best_calibrator(probs, y)
    assert set(scores) == {"platt", "isotonic"}
    cal_out = best_cal.transform(probs)
    assert cal_out.shape == probs.shape
    assert np.all((cal_out >= 0.0) & (cal_out <= 1.0))

    saved = best_cal.save(tmp_path / "calibrator.joblib")
    loaded = ProbabilityCalibrator.load(saved)
    assert np.allclose(loaded.transform(probs), cal_out)


def test_risk_score_bounds_levels_and_research_integrity() -> None:
    low = score_window(0.05, {"qual_blur_score_mean": 80.0, "qual_confidence_mean": 0.8, "pose_pose_usable_mean": 1.0})
    high = score_window(
        0.98,
        {
            "prim_repeated_approach_retreat": 1,
            "prim_prolonged_stay": 1,
            "prim_reaching_toward_vehicle": 1,
            "qual_blur_score_mean": 90.0,
            "qual_confidence_mean": 0.9,
            "pose_pose_usable_mean": 1.0,
        },
    )
    assert 0.0 <= low["risk_score"] <= 100.0
    assert 0.0 <= high["risk_score"] <= 100.0
    assert high["risk_score"] > low["risk_score"]
    assert high["human_review_required"] is True
    assert "THIEF" not in high["notice"].upper()
    assert "repeated_approach" in high["evidence"]
    assert risk_level_from_score(15) == "Normal"
    assert risk_level_from_score(45) == "Unusual"
    assert risk_level_from_score(75) == "Suspicious"
    assert risk_level_from_score(95) == "High-risk"

    df = pd.DataFrame([{"prim_approach": 1}, {"prim_prolonged_stay": 1}])
    scored_df = score_windows_dataframe(df, np.array([0.2, 0.85]))
    assert scored_df["risk_score"].between(0.0, 100.0).all()


def test_hysteresis_prevents_single_frame_alert() -> None:
    hys = HysteresisController(alert_threshold=60.0, clear_threshold=40.0, consecutive_high=3, consecutive_low=5)

    # Single spike should NOT trigger
    assert hys.update(1, 85.0) == "idle"
    assert hys.update(1, 20.0) == "idle"
    assert not hys.is_active(1)

    # 3 consecutive high windows trigger
    assert hys.update(1, 70.0) == "idle"
    assert hys.update(1, 72.0) == "idle"
    assert hys.update(1, 75.0) == "triggered"
    assert hys.is_active(1)

    # Remains active until 5 consecutive low windows
    assert hys.update(1, 50.0) == "ongoing"
    for _ in range(4):
        assert hys.update(1, 30.0) == "ongoing"
    assert hys.update(1, 30.0) == "cleared"
    assert not hys.is_active(1)


def test_alert_manager_writes_valid_jsonl_and_clip(tmp_path: Path) -> None:
    video_path = tmp_path / "src.mp4"
    vw = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (128, 96))
    for _ in range(25):
        vw.write(np.full((96, 128, 3), 40, dtype=np.uint8))
    vw.release()

    mgr = AlertManager(out_dir=tmp_path / "alerts_out", source_video=video_path)
    rec = mgr.emit_alert(
        person_id=12,
        risk_score=78.4,
        evidence=["repeated_approach", "long_vehicle_dwell"],
        bbox=[10, 20, 60, 90],
        window_start=5,
        window_end=15,
        pre_frames=3,
        post_frames=3,
    )

    assert rec["person_id"] == 12
    assert rec["risk_score"] == 78.4
    assert rec["level"] == "Suspicious"
    assert rec["human_review_required"] is True
    assert rec["video_clip"] is not None and Path(rec["video_clip"]).exists()

    lines = (tmp_path / "alerts_out" / "alerts.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    parsed = json.loads(lines[0])
    assert {"timestamp", "person_id", "risk_score", "level", "evidence", "bbox", "video_clip", "human_review_required"}.issubset(
        parsed.keys()
    )


def test_evaluate_run_risk_end_to_end(tmp_path: Path) -> None:
    video_path = tmp_path / "demo.mp4"
    vw = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (200, 160))
    for _ in range(40):
        vw.write(np.full((160, 200, 3), 35, dtype=np.uint8))
    vw.release()

    run_dir = tmp_path / "run"
    run_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for f in range(40):
        rows.append(
            {
                "frame": f,
                "track_id": 2,
                "class": "car",
                "confidence": 0.9,
                "x1": 110.0,
                "y1": 50.0,
                "x2": 180.0,
                "y2": 120.0,
                "blur_score": 80.0,
            }
        )
        rows.append(
            {
                "frame": f,
                "track_id": 1,
                "class": "person",
                "confidence": 0.9,
                "x1": 75.0 + (f % 4) * 5.0,
                "y1": 60.0,
                "x2": 100.0 + (f % 4) * 5.0,
                "y2": 130.0,
                "blur_score": 80.0,
            }
        )
    pd.DataFrame(rows).to_csv(run_dir / "tracks.csv", index=False)

    res = evaluate_run_risk(
        video=video_path,
        run_dir=run_dir,
        fps=10.0,
        scenario="s1",
        pose_enabled=False,
        window_size=15,
        window_stride=5,
        min_window_frames=10,
        alert_threshold=20.0,
        clear_threshold=10.0,
        consecutive_high=2,
        consecutive_low=2,
    )
    assert not res["scored_windows"].empty
    assert (run_dir / "features_scored.parquet").exists()
    assert res["scored_windows"]["risk_score"].between(0.0, 100.0).all()
