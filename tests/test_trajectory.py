"""Unit tests for trajectory feature extraction (PRD Section 7, 24, 28)."""

import numpy as np
import pandas as pd

from src.trajectory import REQUIRED_TRAJECTORY_COLUMNS, extract_trajectory_features


def test_trajectory_features_schema_and_no_nans() -> None:
    rows = []
    # Track 1: moves right at 10 px/frame for 5 frames, then stops for 5 frames
    for f in range(10):
        x = 100.0 + (f * 10.0 if f < 5 else 40.0)
        rows.append(
            {
                "frame": f,
                "track_id": 1,
                "class": "person",
                "confidence": 0.9,
                "x1": x,
                "y1": 100.0,
                "x2": x + 40.0,
                "y2": 200.0,
                "blur_score": 50.0,
            }
        )

    df = pd.DataFrame(rows)
    traj = extract_trajectory_features(df, fps=10.0, stop_speed_thresh=15.0)

    for col in REQUIRED_TRAJECTORY_COLUMNS:
        assert col in traj.columns

    numeric_cols = traj.select_dtypes(include=[np.number]).columns
    assert not traj[numeric_cols].isna().any().any()

    # Frame 1..4 move at 10 px / 0.1s = 100 px/s
    assert np.isclose(traj.loc[1, "speed"], 100.0)
    assert np.isclose(traj.loc[1, "dx"], 10.0)
    # Frames 5..9 are stationary -> dwell_time & stop_duration accumulate
    assert traj.loc[9, "dwell_time"] > traj.loc[5, "dwell_time"]
    assert traj.loc[9, "stop_duration"] > 0.0


def test_trajectory_empty_input() -> None:
    df = pd.DataFrame(columns=["frame", "track_id", "class", "confidence", "x1", "y1", "x2", "y2", "blur_score"])
    traj = extract_trajectory_features(df)
    assert traj.empty
    for col in REQUIRED_TRAJECTORY_COLUMNS:
        assert col in traj.columns
