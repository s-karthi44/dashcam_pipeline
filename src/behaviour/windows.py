"""Temporal window generation, feature grouping, parquet I/O, and leakage-safe splits (PRD Section 13, 14, 16, 24, 28)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.pose.yolo_pose import POSE_FEATURE_COLUMNS
from src.utils.io import ensure_dir

from .primitives import compute_window_primitives

TRAJ_CHANNELS = [
    "center_x",
    "center_y",
    "dx",
    "dy",
    "displacement",
    "speed",
    "acceleration",
    "direction",
    "direction_change",
    "stop_duration",
    "movement_duration",
    "dwell_time",
    "approach_retreat_trend",
]

INTERACTION_CHANNELS = [
    "person_vehicle_distance",
    "center_distance",
    "distance_change",
    "approach_speed",
    "retreat_speed",
    "is_near_vehicle",
    "dwell_time_near_vehicle",
    "time_spent_around_vehicle",
    "repeated_approach_count",
    "repeated_retreat_count",
]

POSE_CHANNELS = [c for c in POSE_FEATURE_COLUMNS if c not in ("frame", "track_id")]

QUALITY_CHANNELS = [
    "blur_score",
    "confidence",
]

FEATURE_SETS = (
    "trajectory_only",
    "trajectory_interaction",
    "trajectory_pose",
    "full",
)


def merge_track_features(
    trajectories_df: pd.DataFrame,
    interactions_df: pd.DataFrame | None = None,
    pose_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Merge person trajectories, person-vehicle interactions, and gated pose features."""
    if trajectories_df.empty:
        return pd.DataFrame()

    df = trajectories_df.copy()
    if "class" in df.columns:
        df = df[df["class"] == "person"].copy()
    if df.empty:
        return pd.DataFrame()

    if interactions_df is not None and not interactions_df.empty:
        inter = interactions_df.rename(columns={"person_track_id": "track_id"})
        merge_cols = ["frame", "track_id"] + [
            c for c in inter.columns if c not in ("frame", "track_id") and c not in df.columns
        ]
        df = df.merge(inter[merge_cols], on=["frame", "track_id"], how="left")

    if pose_df is not None and not pose_df.empty:
        pose_cols = ["frame", "track_id"] + [
            c for c in pose_df.columns if c not in ("frame", "track_id") and c not in df.columns
        ]
        df = df.merge(pose_df[pose_cols], on=["frame", "track_id"], how="left")

    # Fill missing interaction/pose columns cleanly so trajectory-only & fallback modes work
    if "nearest_vehicle_id" not in df.columns:
        df["nearest_vehicle_id"] = -1
    else:
        df["nearest_vehicle_id"] = df["nearest_vehicle_id"].fillna(-1).astype(int)

    for col in INTERACTION_CHANNELS + POSE_CHANNELS + QUALITY_CHANNELS:
        if col not in df.columns:
            df[col] = 0.0
        else:
            df[col] = df[col].fillna(0.0)

    df = df.sort_values(["track_id", "frame"]).reset_index(drop=True)
    return df


def _aggregate_channel(series: pd.Series, prefix: str, name: str) -> dict[str, float]:
    """Compute flat summary statistics for one feature channel over a window."""
    arr = series.to_numpy(dtype=np.float64)
    return {
        f"{prefix}_{name}_mean": float(np.mean(arr)),
        f"{prefix}_{name}_std": float(np.std(arr)),
        f"{prefix}_{name}_min": float(np.min(arr)),
        f"{prefix}_{name}_max": float(np.max(arr)),
        f"{prefix}_{name}_last": float(arr[-1]),
    }


def _resolve_window_label(
    track_id: int,
    win_start: int,
    win_end: int,
    labels_df: pd.DataFrame | None,
) -> str | int:
    """Assign window label by maximum overlap with annotated segments if provided."""
    if labels_df is None or labels_df.empty:
        return "unlabeled"

    sub = labels_df[labels_df["track_id"] == track_id]
    if sub.empty:
        return "normal"

    best_overlap = 0
    best_label: str | int = "normal"
    for rec in sub.to_dict("records"):
        s = int(rec["start_frame"])
        e = int(rec["end_frame"])
        overlap = max(0, min(win_end, e) - max(win_start, s) + 1)
        if overlap > best_overlap:
            best_overlap = overlap
            best_label = rec["label"]
    return best_label


def generate_temporal_windows(
    merged_df: pd.DataFrame,
    window_size: int = 30,
    window_stride: int = 10,
    sampling_rate: int = 1,
    min_window_frames: int = 10,
    labels_df: pd.DataFrame | None = None,
    metadata: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Slide configurable temporal windows per track_id and produce flat features.parquet DataFrame."""
    if window_size < 1 or window_stride < 1 or sampling_rate < 1:
        raise ValueError("window_size, window_stride, and sampling_rate must be >= 1")

    meta = metadata or {}
    if merged_df.empty:
        return pd.DataFrame(
            columns=[
                "track_id",
                "window_start",
                "window_end",
                "window_frames",
                "session_id",
                "location_id",
                "actor_id",
                "label",
            ]
        )

    rows: list[dict[str, Any]] = []
    for tid, grp in merged_df.groupby("track_id", sort=False):
        g = grp.sort_values("frame").iloc[::sampling_rate].reset_index(drop=True)
        n = len(g)
        if n < min_window_frames:
            continue

        starts = list(range(0, max(1, n - window_size + 1), window_stride))
        if n >= min_window_frames and (n - window_size) > 0 and starts[-1] + window_size < n:
            starts.append(n - window_size)

        for start_idx in starts:
            end_idx = min(n, start_idx + window_size)
            win = g.iloc[start_idx:end_idx]
            if len(win) < min_window_frames:
                continue

            win_start = int(win["frame"].iloc[0])
            win_end = int(win["frame"].iloc[-1])

            row: dict[str, Any] = {
                "track_id": int(tid),
                "window_start": win_start,
                "window_end": win_end,
                "window_frames": int(len(win)),
                "session_id": str(meta.get("session_id", "unknown_session")),
                "location_id": str(meta.get("location_id", "unknown_location")),
                "actor_id": str(meta.get("actor_id", "unknown_actor")),
                "label": _resolve_window_label(int(tid), win_start, win_end, labels_df),
            }

            for ch in TRAJ_CHANNELS:
                if ch in win.columns:
                    row.update(_aggregate_channel(win[ch], "traj", ch))

            for ch in INTERACTION_CHANNELS:
                if ch in win.columns:
                    row.update(_aggregate_channel(win[ch], "inter", ch))

            for ch in POSE_CHANNELS:
                if ch in win.columns:
                    row.update(_aggregate_channel(win[ch], "pose", ch))

            for ch in QUALITY_CHANNELS:
                if ch in win.columns:
                    row.update(_aggregate_channel(win[ch], "qual", ch))

            row.update(compute_window_primitives(win))
            rows.append(row)

    if not rows:
        return pd.DataFrame(
            columns=[
                "track_id",
                "window_start",
                "window_end",
                "window_frames",
                "session_id",
                "location_id",
                "actor_id",
                "label",
            ]
        )

    out_df = pd.DataFrame(rows)
    return out_df.sort_values(["window_start", "track_id"]).reset_index(drop=True)


def build_sequence_tensor(
    merged_df: pd.DataFrame,
    window_size: int = 30,
    window_stride: int = 10,
    sampling_rate: int = 1,
    feature_set: str = "full",
) -> tuple[np.ndarray, pd.DataFrame, list[str]]:
    """Build fixed-shape (N, C, T) sequence tensors for temporal deep models like XceptionTime."""
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"Unknown feature_set '{feature_set}'. Choose from: {FEATURE_SETS}")

    channels = list(TRAJ_CHANNELS)
    if feature_set in ("trajectory_interaction", "full"):
        channels.extend(INTERACTION_CHANNELS)
    if feature_set in ("trajectory_pose", "full"):
        channels.extend(POSE_CHANNELS)
    channels.extend(QUALITY_CHANNELS)
    channels = [c for c in channels if c in merged_df.columns]

    if merged_df.empty or not channels:
        return np.zeros((0, len(channels), window_size), dtype=np.float32), pd.DataFrame(), channels

    seqs: list[np.ndarray] = []
    meta_rows: list[dict[str, Any]] = []

    for tid, grp in merged_df.groupby("track_id", sort=False):
        g = grp.sort_values("frame").iloc[::sampling_rate].reset_index(drop=True)
        n = len(g)
        if n == 0:
            continue

        starts = list(range(0, max(1, n - window_size + 1), window_stride))
        for start_idx in starts:
            win = g.iloc[start_idx : start_idx + window_size]
            arr = win[channels].to_numpy(dtype=np.float32).T  # (C, t)
            if arr.shape[1] < window_size:
                pad_width = window_size - arr.shape[1]
                arr = np.pad(arr, ((0, 0), (0, pad_width)), mode="edge")
            seqs.append(arr)
            meta_rows.append(
                {
                    "track_id": int(tid),
                    "window_start": int(win["frame"].iloc[0]),
                    "window_end": int(win["frame"].iloc[-1]),
                    "valid_steps": int(len(win)),
                }
            )

    if not seqs:
        return np.zeros((0, len(channels), window_size), dtype=np.float32), pd.DataFrame(), channels

    tensor = np.stack(seqs, axis=0).astype(np.float32)  # (N, C, T)
    return tensor, pd.DataFrame(meta_rows), channels


def get_feature_columns(df: pd.DataFrame, feature_set: str = "full") -> list[str]:
    """Select flat feature columns corresponding to a PRD ablation feature set."""
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"Unknown feature_set '{feature_set}'. Choose from: {FEATURE_SETS}")

    prefixes = ["traj_", "qual_"]
    if feature_set in ("trajectory_interaction", "full"):
        prefixes.extend(["inter_", "prim_"])
    if feature_set in ("trajectory_pose", "full"):
        prefixes.append("pose_")

    return [c for c in df.columns if any(c.startswith(p) for p in prefixes)]


def split_windows_by_group(
    df: pd.DataFrame,
    group_col: str = "session_id",
    train_groups: list[str] | None = None,
    val_groups: list[str] | None = None,
    test_groups: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split window DataFrame strictly by session/actor/location groups (no frame leakage)."""
    if group_col not in df.columns:
        raise ValueError(f"Group column '{group_col}' missing from features DataFrame.")

    if train_groups is not None and val_groups is not None and test_groups is not None:
        overlap = (
            (set(train_groups) & set(val_groups))
            | (set(train_groups) & set(test_groups))
            | (set(val_groups) & set(test_groups))
        )
        if overlap:
            raise ValueError(f"Leakage detected! Overlapping groups across splits: {sorted(overlap)}")
        return (
            df[df[group_col].isin(train_groups)].copy(),
            df[df[group_col].isin(val_groups)].copy(),
            df[df[group_col].isin(test_groups)].copy(),
        )

    unique_groups = sorted(df[group_col].astype(str).unique().tolist())
    if len(unique_groups) < 3:
        raise ValueError(
            f"Need at least 3 distinct '{group_col}' values for leakage-safe train/val/test split, "
            f"found {len(unique_groups)}: {unique_groups}"
        )

    n = len(unique_groups)
    n_train = max(1, int(round(0.6 * n)))
    n_val = max(1, int(round(0.2 * n)))
    if n_train + n_val >= n:
        n_train = n - 2
        n_val = 1

    tr_g = set(unique_groups[:n_train])
    va_g = set(unique_groups[n_train : n_train + n_val])
    te_g = set(unique_groups[n_train + n_val :])
    return (
        df[df[group_col].astype(str).isin(tr_g)].copy(),
        df[df[group_col].astype(str).isin(va_g)].copy(),
        df[df[group_col].astype(str).isin(te_g)].copy(),
    )


def save_features_parquet(df: pd.DataFrame, out_path: str | Path) -> Path:
    """Save temporal window features to Parquet."""
    p = Path(out_path)
    ensure_dir(p.parent)
    df.to_parquet(p, index=False)
    return p
