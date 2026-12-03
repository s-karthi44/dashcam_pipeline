"""Extract per-track kinematic trajectory features from tracks.csv (PRD Section 7 & 24).

Required output columns include:
  frame, track_id, center_x, center_y, dx, dy, speed, acceleration,
  direction, direction_change, dwell_time
plus stop_duration, movement_duration, displacement, and approach_retreat_trend.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.io import ensure_dir

REQUIRED_TRAJECTORY_COLUMNS = [
    "frame",
    "track_id",
    "center_x",
    "center_y",
    "dx",
    "dy",
    "speed",
    "acceleration",
    "direction",
    "direction_change",
    "dwell_time",
]


def _wrap_angle_diff(curr: np.ndarray, prev: np.ndarray) -> np.ndarray:
    """Wrap angular difference into [-pi, pi]."""
    diff = curr - prev
    return (diff + np.pi) % (2.0 * np.pi) - np.pi


def extract_trajectory_features(
    tracks_df: pd.DataFrame,
    fps: float = 30.0,
    stop_speed_thresh: float = 15.0,
) -> pd.DataFrame:
    """Compute trajectory features per track_id without unexpected NaNs.

    Args:
        tracks_df: DataFrame matching tracks.csv schema.
        fps: Video frame rate used to convert frame deltas into seconds.
        stop_speed_thresh: Speed threshold (pixels/sec) below which track is considered stopped.
    """
    if fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}")

    expected_cols = ["frame", "track_id", "x1", "y1", "x2", "y2"]
    missing = [c for c in expected_cols if c not in tracks_df.columns]
    if missing:
        raise ValueError(f"tracks_df missing required columns: {missing}")

    output_cols = [
        "frame",
        "track_id",
        "class",
        "confidence",
        "blur_score",
        "center_x",
        "center_y",
        "box_w",
        "box_h",
        "dx",
        "dy",
        "displacement",
        "net_displacement",
        "speed",
        "acceleration",
        "direction",
        "direction_change",
        "stop_duration",
        "movement_duration",
        "dwell_time",
        "approach_retreat_trend",
    ]
    if tracks_df.empty:
        return pd.DataFrame(columns=output_cols)

    df = tracks_df.copy()
    if "class" not in df.columns:
        df["class"] = "unknown"
    if "confidence" not in df.columns:
        df["confidence"] = 1.0
    if "blur_score" not in df.columns:
        df["blur_score"] = 0.0

    # Deduplicate same (track_id, frame) keeping highest confidence if any upstream glitch occurs
    df = df.sort_values(["track_id", "frame", "confidence"], ascending=[True, True, False])
    df = df.drop_duplicates(subset=["track_id", "frame"], keep="first").reset_index(drop=True)

    df["center_x"] = (df["x1"].astype(float) + df["x2"].astype(float)) / 2.0
    df["center_y"] = (df["y1"].astype(float) + df["y2"].astype(float)) / 2.0
    df["box_w"] = np.maximum(0.0, df["x2"].astype(float) - df["x1"].astype(float))
    df["box_h"] = np.maximum(0.0, df["y2"].astype(float) - df["y1"].astype(float))

    results: list[pd.DataFrame] = []
    for _, grp in df.groupby("track_id", sort=False):
        g = grp.sort_values("frame").copy()
        frames = g["frame"].to_numpy(dtype=np.float64)
        cx = g["center_x"].to_numpy(dtype=np.float64)
        cy = g["center_y"].to_numpy(dtype=np.float64)
        bh = g["box_h"].to_numpy(dtype=np.float64)
        n = len(g)

        dx = np.zeros(n, dtype=np.float64)
        dy = np.zeros(n, dtype=np.float64)
        dt = np.full(n, 1.0 / fps, dtype=np.float64)
        disp = np.zeros(n, dtype=np.float64)
        speed = np.zeros(n, dtype=np.float64)
        accel = np.zeros(n, dtype=np.float64)
        direction = np.zeros(n, dtype=np.float64)
        dir_change = np.zeros(n, dtype=np.float64)
        stop_dur = np.zeros(n, dtype=np.float64)
        move_dur = np.zeros(n, dtype=np.float64)
        dwell_time = np.zeros(n, dtype=np.float64)
        approach_trend = np.zeros(n, dtype=np.float64)

        net_disp = np.hypot(cx - cx[0], cy - cy[0])

        if n > 1:
            df_frames = np.maximum(1.0, np.diff(frames))
            dt[1:] = df_frames / fps
            dx[1:] = np.diff(cx)
            dy[1:] = np.diff(cy)
            disp[1:] = np.hypot(dx[1:], dy[1:])
            speed[1:] = disp[1:] / dt[1:]
            accel[1:] = np.diff(speed) / dt[1:]

            moving_step = disp > 1e-6
            direction[moving_step] = np.arctan2(dy[moving_step], dx[moving_step])
            for i in range(1, n):
                if not moving_step[i]:
                    direction[i] = direction[i - 1]
                elif moving_step[i - 1]:
                    dir_change[i] = _wrap_angle_diff(direction[i], direction[i - 1])

            # Approach/retreat trend using normalized bounding-box height change rate
            # Positive => growing apparent size (approaching camera); Negative => receding
            dh = np.diff(bh)
            scale = np.maximum(bh[:-1], 1.0)
            approach_trend[1:] = (dh / scale) / dt[1:]

        # Cumulative stop/dwell and movement durations
        for i in range(n):
            step_dt = dt[i] if i > 0 else 0.0
            if speed[i] <= stop_speed_thresh:
                stop_dur[i] = (stop_dur[i - 1] if i > 0 else 0.0) + step_dt
                move_dur[i] = move_dur[i - 1] if i > 0 else 0.0
                dwell_time[i] = stop_dur[i]
            else:
                stop_dur[i] = 0.0
                move_dur[i] = (move_dur[i - 1] if i > 0 else 0.0) + step_dt
                dwell_time[i] = 0.0

        g["dx"] = dx
        g["dy"] = dy
        g["displacement"] = disp
        g["net_displacement"] = net_disp
        g["speed"] = speed
        g["acceleration"] = accel
        g["direction"] = direction
        g["direction_change"] = dir_change
        g["stop_duration"] = stop_dur
        g["movement_duration"] = move_dur
        g["dwell_time"] = dwell_time
        g["approach_retreat_trend"] = approach_trend
        results.append(g[output_cols])

    out = pd.concat(results, ignore_index=True)
    out = out.sort_values(["frame", "track_id"]).reset_index(drop=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract trajectory features from tracks.csv")
    parser.add_argument("--tracks", required=True, help="Path to tracks.csv")
    parser.add_argument("--out", default=None, help="Output trajectories.csv path")
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--stop-speed-thresh", type=float, default=15.0)
    args = parser.parse_args()

    tracks_path = Path(args.tracks)
    out_path = Path(args.out) if args.out else tracks_path.parent / "trajectories.csv"
    ensure_dir(out_path.parent)

    tracks_df = pd.read_csv(tracks_path)
    traj_df = extract_trajectory_features(
        tracks_df,
        fps=args.fps,
        stop_speed_thresh=args.stop_speed_thresh,
    )
    traj_df.to_csv(out_path, index=False)
    print(f"Saved {len(traj_df)} trajectory rows to {out_path}")


if __name__ == "__main__":
    main()
