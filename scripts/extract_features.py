"""Generate trajectories.csv, interactions.csv, optional pose_features.csv, and features.parquet."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.behaviour import generate_temporal_windows, merge_track_features, save_features_parquet
from src.interaction.person_vehicle import extract_person_vehicle_interactions
from src.pose.yolo_pose import YOLOPoseEstimator, extract_pose_features_from_video
from src.trajectory.features import extract_trajectory_features
from src.utils.io import ensure_dir, load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract temporal window features into features.parquet")
    parser.add_argument("--tracks", required=True, help="Path to tracks.csv")
    parser.add_argument("--video", default=None, help="Optional video path for YOLO-Pose extraction")
    parser.add_argument("--pose", default=None, help="Optional precomputed pose_features.csv")
    parser.add_argument("--labels", default=None, help="Optional window labels CSV (track_id,start_frame,end_frame,label)")
    parser.add_argument("--out", default=None, help="Output features.parquet path")
    parser.add_argument("--config", default=None)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--window-size", type=int, default=None)
    parser.add_argument("--window-stride", type=int, default=None)
    parser.add_argument("--sampling-rate", type=int, default=None)
    parser.add_argument("--min-window-frames", type=int, default=None)
    parser.add_argument("--session-id", default="session_0")
    parser.add_argument("--location-id", default="location_0")
    parser.add_argument("--actor-id", default="actor_0")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    beh_cfg = cfg.get("behaviour", {})
    pose_cfg = cfg.get("pose", {})

    tracks_path = Path(args.tracks)
    out_dir = tracks_path.parent
    out_parquet = Path(args.out) if args.out else out_dir / "features.parquet"
    ensure_dir(out_parquet.parent)

    tracks_df = pd.read_csv(tracks_path)
    traj_df = extract_trajectory_features(tracks_df, fps=args.fps)
    inter_df = extract_person_vehicle_interactions(tracks_df, fps=args.fps)

    traj_df.to_csv(out_dir / "trajectories.csv", index=False)
    inter_df.to_csv(out_dir / "interactions.csv", index=False)

    pose_df = None
    if args.pose:
        pose_df = pd.read_csv(args.pose)
    elif args.video and pose_cfg.get("enabled", True):
        estimator = YOLOPoseEstimator(
            weights=pose_cfg.get("weights", "yolov8n-pose.pt"),
            conf=pose_cfg.get("confidence", 0.25),
            imgsz=pose_cfg.get("image_size", 960),
            device=args.device,
            min_box_height=pose_cfg.get("min_box_height", 80),
            min_box_width=pose_cfg.get("min_box_width", 24),
            min_keypoint_confidence=pose_cfg.get("min_keypoint_confidence", 0.40),
        )
        pose_df = extract_pose_features_from_video(
            video=args.video,
            tracks_df=tracks_df,
            out_csv=out_dir / "pose_features.csv",
            pose_estimator=estimator,
            enhance=cfg.get("enhancement", {}).get("mode", "classical_fast"),
            fps=args.fps,
        )

    labels_df = pd.read_csv(args.labels) if args.labels else None
    merged = merge_track_features(traj_df, inter_df, pose_df)
    windows_df = generate_temporal_windows(
        merged,
        window_size=args.window_size or int(beh_cfg.get("window_size", 30)),
        window_stride=args.window_stride or int(beh_cfg.get("window_stride", 10)),
        sampling_rate=args.sampling_rate or int(beh_cfg.get("sampling_rate", 1)),
        min_window_frames=args.min_window_frames or int(beh_cfg.get("min_window_frames", 10)),
        labels_df=labels_df,
        metadata={
            "session_id": args.session_id,
            "location_id": args.location_id,
            "actor_id": args.actor_id,
        },
    )
    save_features_parquet(windows_df, out_parquet)
    print(f"Saved {len(windows_df)} windows ({windows_df.shape[1]} columns) to {out_parquet}")


if __name__ == "__main__":
    main()
