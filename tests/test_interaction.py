"""Unit tests for person-vehicle interaction extraction (PRD Section 8 & 28)."""

import numpy as np
import pandas as pd

from src.interaction import (
    bbox_distance,
    extract_person_vehicle_interactions,
    summarize_interactions,
)


def test_bbox_distance_non_negative_and_zero_on_overlap() -> None:
    a = np.array([0.0, 0.0, 10.0, 10.0])
    b = np.array([13.0, 14.0, 20.0, 20.0])
    assert np.isclose(bbox_distance(a, b), 5.0)
    overlap = np.array([5.0, 5.0, 15.0, 15.0])
    assert bbox_distance(a, overlap) == 0.0


def test_interaction_approach_dwell_and_retreat() -> None:
    # Parked car at x=[300, 420], y=[100, 200] across frames 0..7
    # Person approaches (frames 0..3), stays near (3..4), retreats (5..7)
    person_xs = [100, 160, 220, 270, 270, 230, 180, 120]
    rows = []
    for f, px in enumerate(person_xs):
        rows.append(
            {
                "frame": f,
                "track_id": 2,
                "class": "car",
                "confidence": 0.95,
                "x1": 300.0,
                "y1": 100.0,
                "x2": 420.0,
                "y2": 200.0,
                "blur_score": 60.0,
            }
        )
        rows.append(
            {
                "frame": f,
                "track_id": 1,
                "class": "person",
                "confidence": 0.9,
                "x1": float(px),
                "y1": 110.0,
                "x2": float(px + 30.0),
                "y2": 200.0,
                "blur_score": 60.0,
            }
        )

    df = pd.DataFrame(rows)
    inter = extract_person_vehicle_interactions(
        df,
        fps=10.0,
        near_distance_px=40.0,
        around_distance_px=120.0,
        approach_speed_thresh=50.0,
    )

    assert len(inter) == len(person_xs)
    assert (inter["person_vehicle_distance"] >= 0.0).all()
    assert (inter["center_distance"] >= 0.0).all()
    assert inter["nearest_vehicle_id"].eq(2).all()
    assert inter["repeated_approach_count"].iloc[-1] >= 1
    assert inter["repeated_retreat_count"].iloc[-1] >= 1
    assert inter["dwell_time_near_vehicle"].iloc[-1] > 0.0

    summary = summarize_interactions(inter)
    assert len(summary) == 1
    assert summary.loc[0, "interaction_start_frame"] == 0
    assert summary.loc[0, "interaction_end_frame"] == 7
    assert summary.loc[0, "min_distance"] == 0.0


def test_interaction_no_vehicles_returns_non_negative_defaults() -> None:
    df = pd.DataFrame(
        [
            {
                "frame": 0,
                "track_id": 1,
                "class": "person",
                "confidence": 0.9,
                "x1": 10.0,
                "y1": 10.0,
                "x2": 40.0,
                "y2": 90.0,
                "blur_score": 40.0,
            }
        ]
    )
    inter = extract_person_vehicle_interactions(df)
    assert len(inter) == 1
    assert inter.loc[0, "nearest_vehicle_id"] == -1
    assert inter.loc[0, "person_vehicle_distance"] == 0.0
