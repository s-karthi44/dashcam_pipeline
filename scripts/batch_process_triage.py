"""Batch-process dashcam clips listed in triage.csv (pipeline -> pose/features -> CVAT export).

Supports filtering by camera ('static'/'moving'), tag, lighting, resume-on-rerun,
and merging all processed windows into a combined Parquet file.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from scripts.export_cvat_preannotations import export_cvat_preannotations
from src.behaviour import generate_temporal_windows, merge_track_features, save_features_parquet
from src.interaction import extract_person_vehicle_interactions
from src.pipeline import run as run_pipeline
from src.pose import YOLOPoseEstimator, extract_pose_features_from_video
from src.trajectory import extract_trajectory_features
from src.utils.io import ensure_dir, load_config, write_json


def filter_triage_rows(
    triage_df: pd.DataFrame,
    camera: str = "static",
    tags: list[str] | None = None,
    min_person_frames: int = 1,
    limit: int | None = None,
) -> pd.DataFrame:
    """Filter triage.csv rows cleanly for batch processing."""
    df = triage_df.copy()
    if "readable" in df.columns:
        df = df[df["readable"].astype(str).str.lower() == "true"]
    if camera != "all" and "camera" in df.columns:
        df = df[df["camera"].astype(str) == camera]
    if tags and "tag" in df.columns:
        df = df[df["tag"].astype(str).isin(tags)]
    if min_person_frames > 0 and "frames_with_person" in df.columns:
        df = df[pd.to_numeric(df["frames_with_person"], errors="coerce").fillna(0) >= min_person_frames]
    df = df.reset_index(drop=True)
    if limit is not None and limit > 0:
        df = df.iloc[:limit].copy()
    return df


def process_triage_batch(
    triage_csv: str | Path,
    out_root: str | Path,
    video_root: str | Path | None = None,
    camera: str = "static",
    tags: list[str] | None = None,
    min_person_frames: int = 1,
    limit: int | None = None,
    enhance: str = "classical_fast",
    weights: str | Path = "yolov8n.pt",
    pose_weights: str | Path = "yolov8n-pose.pt",
    pose_enabled: bool = True,
    conf: float = 0.25,
    imgsz: int = 960,
    stride: int = 1,
    max_frames: int | None = None,
    save_video: bool = True,
    device: str | int | None = None,
    default_label: str = "normal",
    overwrite: bool = False,
) -> tuple[pd.DataFrame, Path | None]:
    """Process filtered clips from triage.csv with resume support."""
    triage_df = pd.read_csv(triage_csv)
    selected = filter_triage_rows(
        triage_df,
        camera=camera,
        tags=tags,
        min_person_frames=min_person_frames,
        limit=limit,
    )

    out_dir = ensure_dir(out_root)
    cfg = load_config()
    beh_cfg = cfg.get("behaviour", {})
    pose_cfg = cfg.get("pose", {})

    pose_estimator = (
        YOLOPoseEstimator(
            weights=pose_weights,
            conf=float(pose_cfg.get("confidence", 0.25)),
            imgsz=int(pose_cfg.get("image_size", imgsz)),
            device=device,
            min_box_height=float(pose_cfg.get("min_box_height", 80)),
            min_box_width=float(pose_cfg.get("min_box_width", 24)),
            min_keypoint_confidence=float(pose_cfg.get("min_keypoint_confidence", 0.40)),
        )
        if pose_enabled
        else None
    )

    batch_rows: list[dict[str, Any]] = []
    all_windows: list[pd.DataFrame] = []

    for i, rec in enumerate(selected.to_dict("records"), start=1):
        fname = str(rec["file"])
        stem = Path(fname).stem
        clip_dir = ensure_dir(out_dir / stem)
        video_path = Path(video_root) / fname if video_root else Path(str(rec["path"]))

        if not video_path.exists():
            batch_rows.append({"file": fname, "status": "missing_video", "path": str(video_path)})
            continue

        pq_path = clip_dir / "features.parquet"
        sum_path = clip_dir / "summary.json"
        if not overwrite and pq_path.exists() and sum_path.exists():
            print(f"[{i}/{len(selected)}] Skipping already processed: {fname}", flush=True)
            all_windows.append(pd.read_parquet(pq_path))
            batch_rows.append({"file": fname, "status": "skipped_existing", "out_dir": str(clip_dir)})
            continue

        print(f"[{i}/{len(selected)}] Processing {fname} ({rec.get('tag', '')})...", flush=True)
        summary = run_pipeline(
            video=video_path,
            out=clip_dir,
            enhance=enhance,
            weights=weights,
            conf=conf,
            imgsz=imgsz,
            stride=stride,
            max_frames=max_frames,
            save_video=save_video,
            device=device,
            scenario="s1" if str(rec.get("camera", camera)) == "static" else "s2",
        )

        fps = float(summary.get("source_fps") or rec.get("fps") or 20.0)
        tracks_df = pd.read_csv(clip_dir / "tracks.csv")
        traj_df = extract_trajectory_features(tracks_df, fps=fps)
        inter_df = extract_person_vehicle_interactions(tracks_df, fps=fps)
        traj_df.to_csv(clip_dir / "trajectories.csv", index=False)
        inter_df.to_csv(clip_dir / "interactions.csv", index=False)

        pose_df = None
        if pose_estimator is not None and not tracks_df.empty:
            pose_df = extract_pose_features_from_video(
                video=video_path,
                tracks_df=tracks_df,
                out_csv=clip_dir / "pose_features.csv",
                pose_estimator=pose_estimator,
                enhance=enhance,
                fps=fps,
            )

        # Derive date-based session_id (e.g. 2026_05_21) for leakage-safe grouping
        parts = stem.split("_")
        session_id = "_".join(parts[:3]) if len(parts) >= 3 else stem
        merged = merge_track_features(traj_df, inter_df, pose_df)
        windows_df = generate_temporal_windows(
            merged,
            window_size=int(beh_cfg.get("window_size", 30)),
            window_stride=int(beh_cfg.get("window_stride", 10)),
            sampling_rate=int(beh_cfg.get("sampling_rate", 1)),
            min_window_frames=int(beh_cfg.get("min_window_frames", 10)),
            metadata={
                "session_id": session_id,
                "location_id": f"clip_{stem}",
                "actor_id": f"unassigned_{stem}",
            },
        )
        if not windows_df.empty:
            windows_df["clip_file"] = fname
            windows_df["lighting"] = str(rec.get("lighting", "unknown"))
            windows_df["triage_tag"] = str(rec.get("tag", ""))
            windows_df["label"] = default_label
            all_windows.append(windows_df)
        save_features_parquet(windows_df, pq_path)

        export_cvat_preannotations(
            tracks_csv=clip_dir / "tracks.csv",
            out_dir=clip_dir,
            video_path=video_path,
            summary_path=sum_path,
            clip_category="continuous_normal" if default_label == "normal" else None,
        )

        batch_rows.append(
            {
                "file": fname,
                "status": "processed",
                "frames": summary.get("frames_processed", 0),
                "fps": summary.get("pipeline_fps", 0.0),
                "windows": len(windows_df),
                "out_dir": str(clip_dir),
            }
        )

    batch_df = pd.DataFrame(batch_rows)
    batch_df.to_csv(out_dir / "batch_summary.csv", index=False)

    merged_pq: Path | None = None
    if all_windows:
        merged_df = pd.concat(all_windows, ignore_index=True)
        merged_pq = save_features_parquet(merged_df, out_dir / "merged_features.parquet")
        write_json(
            out_dir / "batch_stats.json",
            {
                "clips_selected": len(selected),
                "clips_processed_or_resumed": len(all_windows),
                "total_windows": len(merged_df),
            },
        )
    return batch_df, merged_pq


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch-process triage.csv clips on Colab or local")
    parser.add_argument("--triage", required=True, help="Path to triage.csv")
    parser.add_argument("--out", required=True, help="Output root directory")
    parser.add_argument("--video-root", default=None, help="Directory holding the MP4 files")
    parser.add_argument("--camera", default="static", choices=["static", "moving", "all"])
    parser.add_argument("--tags", nargs="+", default=["REVIEW_person_near_vehicle", "person_present"])
    parser.add_argument("--min-person-frames", type=int, default=1)
    parser.add_argument("--limit", type=int, default=None, help="Optional max clips to process")
    parser.add_argument("--enhance", default="classical_fast")
    parser.add_argument("--weights", default="yolov8n.pt")
    parser.add_argument("--pose-weights", default="yolov8n-pose.pt")
    parser.add_argument("--no-pose", action="store_true")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--device", default=None)
    parser.add_argument("--default-label", default="normal")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    batch_df, merged_pq = process_triage_batch(
        triage_csv=args.triage,
        out_root=args.out,
        video_root=args.video_root,
        camera=args.camera,
        tags=args.tags,
        min_person_frames=args.min_person_frames,
        limit=args.limit,
        enhance=args.enhance,
        weights=args.weights,
        pose_weights=args.pose_weights,
        pose_enabled=not args.no_pose,
        conf=args.conf,
        imgsz=args.imgsz,
        stride=args.stride,
        max_frames=args.max_frames,
        save_video=not args.no_video,
        device=args.device,
        default_label=args.default_label,
        overwrite=args.overwrite,
    )
    print(batch_df.to_string(index=False))
    if merged_pq:
        print(f"Merged features saved to {merged_pq}")


if __name__ == "__main__":
    main()
