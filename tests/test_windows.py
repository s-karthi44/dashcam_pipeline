"""Unit tests for behaviour primitives, temporal windows, parquet I/O, and group splits (PRD Section 28)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.behaviour import (
    build_sequence_tensor,
    extract_evidence_tags,
    generate_temporal_windows,
    get_feature_columns,
    merge_track_features,
    save_features_parquet,
    split_windows_by_group,
)
from src.interaction import extract_person_vehicle_interactions
from src.trajectory import extract_trajectory_features


def _synthetic_tracks(num_frames: int = 45) -> pd.DataFrame:
    rows = []
    for f in range(num_frames):
        # Parked car
        rows.append(
            {
                "frame": f,
                "track_id": 10,
                "class": "car",
                "confidence": 0.95,
                "x1": 300.0,
                "y1": 100.0,
                "x2": 450.0,
                "y2": 220.0,
                "blur_score": 55.0,
            }
        )
        # Person approaching and staying near vehicle
        px = 180.0 + min(f, 15) * 7.0
        rows.append(
            {
                "frame": f,
                "track_id": 1,
                "class": "person",
                "confidence": 0.90,
                "x1": px,
                "y1": 110.0,
                "x2": px + 35.0,
                "y2": 220.0,
                "blur_score": 55.0,
            }
        )
    return pd.DataFrame(rows)


def test_temporal_windows_parquet_and_feature_subsets(tmp_path: Path) -> None:
    tracks = _synthetic_tracks(45)
    traj = extract_trajectory_features(tracks, fps=10.0)
    inter = extract_person_vehicle_interactions(tracks, fps=10.0, near_distance_px=50.0)

    merged = merge_track_features(traj, inter, pose_df=None)
    assert not merged.isna().any().any()

    win_df = generate_temporal_windows(
        merged,
        window_size=30,
        window_stride=10,
        sampling_rate=1,
        min_window_frames=10,
        metadata={"session_id": "s1", "location_id": "loc1", "actor_id": "a1"},
    )
    assert len(win_df) >= 2
    assert {"track_id", "window_start", "window_end", "label", "session_id"}.issubset(win_df.columns)

    traj_cols = set(get_feature_columns(win_df, "trajectory_only"))
    ti_cols = set(get_feature_columns(win_df, "trajectory_interaction"))
    tp_cols = set(get_feature_columns(win_df, "trajectory_pose"))
    full_cols = set(get_feature_columns(win_df, "full"))

    assert traj_cols < ti_cols < full_cols
    assert traj_cols < tp_cols < full_cols

    tags = extract_evidence_tags(win_df.iloc[0])
    assert isinstance(tags, list)
    assert "approach" in tags or "prolonged_stay" in tags

    pq_path = save_features_parquet(win_df, tmp_path / "features.parquet")
    reloaded = pd.read_parquet(pq_path)
    assert reloaded.shape == win_df.shape


def test_sequence_tensor_shape_and_group_splits() -> None:
    tracks = _synthetic_tracks(65)
    traj = extract_trajectory_features(tracks, fps=15.0)
    inter = extract_person_vehicle_interactions(tracks, fps=15.0)
    merged = merge_track_features(traj, inter, pose_df=None)

    tensor, meta, channels = build_sequence_tensor(
        merged,
        window_size=30,
        window_stride=10,
        feature_set="full",
    )
    assert tensor.ndim == 3
    assert tensor.shape[0] == len(meta)
    assert tensor.shape[1] == len(channels)
    assert tensor.shape[2] == 30
    assert not np.isnan(tensor).any()

    # Group split leakage check
    win_a = generate_temporal_windows(merged, window_size=30, window_stride=15, metadata={"session_id": "s1"})
    win_b = generate_temporal_windows(merged, window_size=30, window_stride=15, metadata={"session_id": "s2"})
    win_c = generate_temporal_windows(merged, window_size=30, window_stride=15, metadata={"session_id": "s3"})
    all_win = pd.concat([win_a, win_b, win_c], ignore_index=True)

    tr, va, te = split_windows_by_group(all_win, group_col="session_id")
    assert set(tr["session_id"]).isdisjoint(set(va["session_id"]))
    assert set(tr["session_id"]).isdisjoint(set(te["session_id"]))
    assert set(va["session_id"]).isdisjoint(set(te["session_id"]))

    with pytest.raises(ValueError):
        split_windows_by_group(
            all_win,
            group_col="session_id",
            train_groups=["s1"],
            val_groups=["s1"],
            test_groups=["s3"],
        )
