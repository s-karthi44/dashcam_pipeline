"""S2 Moving-Dashcam Ego-Motion Compensation (PRD Section 5, 6, 30).

Order: Detection -> Tracking -> Ego-motion estimation -> Compensation -> Trajectory features.
Uses background feature selection + Lucas-Kanade optical flow + RANSAC affine estimation
(or homography when explicitly justified).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

from src.trajectory import extract_trajectory_features
from src.utils.io import ensure_dir, write_json


def build_background_mask(
    height: int,
    width: int,
    boxes_xyxy: np.ndarray | list[list[float]] | None = None,
    box_margin: int = 12,
    border_ignore: int = 10,
) -> np.ndarray:
    """Create a uint8 binary mask (255 = background, 0 = foreground/border) for feature selection."""
    mask = np.full((height, width), 255, dtype=np.uint8)
    if border_ignore > 0 and height > 2 * border_ignore and width > 2 * border_ignore:
        mask[:border_ignore, :] = 0
        mask[height - border_ignore :, :] = 0
        mask[:, :border_ignore] = 0
        mask[:, width - border_ignore :] = 0

    if boxes_xyxy is not None and len(boxes_xyxy) > 0:
        for box in boxes_xyxy:
            x1 = max(0, int(np.floor(float(box[0]))) - box_margin)
            y1 = max(0, int(np.floor(float(box[1]))) - box_margin)
            x2 = min(width, int(np.ceil(float(box[2]))) + box_margin)
            y2 = min(height, int(np.ceil(float(box[3]))) + box_margin)
            if x2 > x1 and y2 > y1:
                mask[y1:y2, x1:x2] = 0
    return mask


def estimate_frame_transform(
    prev_gray: np.ndarray,
    curr_gray: np.ndarray,
    prev_boxes_xyxy: np.ndarray | list[list[float]] | None = None,
    method: str = "affine",
    max_corners: int = 250,
    quality_level: float = 0.01,
    min_distance: int = 12,
    ransac_thresh: float = 3.0,
    min_inliers: int = 8,
) -> dict[str, Any]:
    """Estimate background camera motion from prev_gray -> curr_gray using LK + RANSAC.

    Returns a dictionary containing the 3x3 homogeneous matrix M (prev -> curr),
    motion summary (dx_cam, dy_cam, dtheta_deg, scale), and transform_confidence.
    """
    h, w = prev_gray.shape[:2]
    mask = build_background_mask(h, w, prev_boxes_xyxy)

    pts0 = cv2.goodFeaturesToTrack(
        prev_gray,
        maxCorners=max_corners,
        qualityLevel=quality_level,
        minDistance=min_distance,
        mask=mask,
        blockSize=7,
    )

    identity = np.eye(3, dtype=np.float64)
    if pts0 is None or len(pts0) < min_inliers:
        return {
            "matrix": identity,
            "dx_cam": 0.0,
            "dy_cam": 0.0,
            "dtheta_deg": 0.0,
            "scale": 1.0,
            "num_features": 0 if pts0 is None else int(len(pts0)),
            "num_inliers": 0,
            "inlier_ratio": 0.0,
            "transform_confidence": 0.0,
            "valid": False,
        }

    pts1, status, _ = cv2.calcOpticalFlowPyrLK(
        prev_gray,
        curr_gray,
        pts0,
        None,
        winSize=(21, 21),
        maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
    )

    good = (status.ravel() == 1)
    p0 = pts0[good].reshape(-1, 2)
    p1 = pts1[good].reshape(-1, 2)
    if len(p0) < min_inliers:
        return {
            "matrix": identity,
            "dx_cam": 0.0,
            "dy_cam": 0.0,
            "dtheta_deg": 0.0,
            "scale": 1.0,
            "num_features": int(len(p0)),
            "num_inliers": 0,
            "inlier_ratio": 0.0,
            "transform_confidence": 0.0,
            "valid": False,
        }

    if method == "homography":
        H, inliers = cv2.findHomography(p0, p1, cv2.RANSAC, ransac_thresh)
        if H is None or abs(H[2, 2]) < 1e-6:
            return {
                "matrix": identity,
                "dx_cam": 0.0,
                "dy_cam": 0.0,
                "dtheta_deg": 0.0,
                "scale": 1.0,
                "num_features": int(len(p0)),
                "num_inliers": 0,
                "inlier_ratio": 0.0,
                "transform_confidence": 0.0,
                "valid": False,
            }
        mat3 = H / H[2, 2]
        inlier_mask = inliers.ravel().astype(bool) if inliers is not None else np.ones(len(p0), dtype=bool)
    else:
        M, inliers = cv2.estimateAffine2D(
            p0,
            p1,
            method=cv2.RANSAC,
            ransacReprojThreshold=ransac_thresh,
            maxIters=2000,
            confidence=0.99,
        )
        if M is None:
            return {
                "matrix": identity,
                "dx_cam": 0.0,
                "dy_cam": 0.0,
                "dtheta_deg": 0.0,
                "scale": 1.0,
                "num_features": int(len(p0)),
                "num_inliers": 0,
                "inlier_ratio": 0.0,
                "transform_confidence": 0.0,
                "valid": False,
            }
        mat3 = np.vstack([M, [0.0, 0.0, 1.0]])
        inlier_mask = inliers.ravel().astype(bool) if inliers is not None else np.ones(len(p0), dtype=bool)

    n_feat = int(len(p0))
    n_inl = int(inlier_mask.sum())
    inlier_ratio = float(n_inl / max(n_feat, 1))
    valid = n_inl >= min_inliers and inlier_ratio >= 0.25

    # Quality/confidence combines inlier ratio and absolute inlier count saturation
    conf = float(np.clip(inlier_ratio * min(1.0, n_inl / 40.0), 0.0, 1.0)) if valid else 0.0
    if not valid:
        mat3 = identity

    dx_cam = float(mat3[0, 2])
    dy_cam = float(mat3[1, 2])
    scale = float(np.hypot(mat3[0, 0], mat3[1, 0]))
    dtheta_deg = float(np.degrees(np.arctan2(mat3[1, 0], mat3[0, 0])))

    return {
        "matrix": mat3,
        "dx_cam": round(dx_cam, 4),
        "dy_cam": round(dy_cam, 4),
        "dtheta_deg": round(dtheta_deg, 4),
        "scale": round(scale, 5),
        "num_features": n_feat,
        "num_inliers": n_inl,
        "inlier_ratio": round(inlier_ratio, 4),
        "transform_confidence": round(conf, 4),
        "valid": bool(valid),
    }


def _warp_point(mat3: np.ndarray, x: float, y: float) -> tuple[float, float]:
    vec = mat3 @ np.array([x, y, 1.0], dtype=np.float64)
    w = vec[2] if abs(vec[2]) > 1e-8 else 1.0
    return float(vec[0] / w), float(vec[1] / w)


def estimate_camera_motion_sequence(
    video: str | Path,
    tracks_df: pd.DataFrame,
    method: str = "affine",
    max_frames: int | None = None,
) -> tuple[pd.DataFrame, dict[int, dict[str, Any]]]:
    """Estimate per-processed-frame camera transforms across the frames present in tracks_df."""
    if tracks_df.empty:
        return pd.DataFrame(), {}

    target_frames = sorted(tracks_df["frame"].astype(int).unique().tolist())
    if max_frames is not None:
        target_frames = target_frames[:max_frames]
    target_set = set(target_frames)

    boxes_by_frame: dict[int, np.ndarray] = {}
    for f, grp in tracks_df.groupby("frame"):
        boxes_by_frame[int(f)] = grp[["x1", "y1", "x2", "y2"]].to_numpy(dtype=np.float64)

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"cannot open video: {video}")

    motion_rows: list[dict[str, Any]] = []
    transforms_by_frame: dict[int, dict[str, Any]] = {}

    prev_gray: np.ndarray | None = None
    prev_frame_idx: int | None = None
    max_target = target_frames[-1]

    idx = -1
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        if idx in target_set:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if prev_gray is None:
                est = {
                    "matrix": np.eye(3, dtype=np.float64),
                    "dx_cam": 0.0,
                    "dy_cam": 0.0,
                    "dtheta_deg": 0.0,
                    "scale": 1.0,
                    "num_features": 0,
                    "num_inliers": 0,
                    "inlier_ratio": 1.0,
                    "transform_confidence": 1.0,
                    "valid": True,
                }
            else:
                est = estimate_frame_transform(
                    prev_gray,
                    gray,
                    prev_boxes_xyxy=boxes_by_frame.get(prev_frame_idx),
                    method=method,
                )
            transforms_by_frame[idx] = est
            motion_rows.append(
                {
                    "frame": idx,
                    "prev_frame": idx if prev_frame_idx is None else prev_frame_idx,
                    "dx_cam": est["dx_cam"],
                    "dy_cam": est["dy_cam"],
                    "dtheta_deg": est["dtheta_deg"],
                    "scale": est["scale"],
                    "num_features": est["num_features"],
                    "num_inliers": est["num_inliers"],
                    "inlier_ratio": est["inlier_ratio"],
                    "transform_confidence": est["transform_confidence"],
                    "valid": est["valid"],
                }
            )
            prev_gray = gray
            prev_frame_idx = idx
        if idx >= max_target:
            break

    cap.release()
    return pd.DataFrame(motion_rows), transforms_by_frame


def compensate_tracks(
    tracks_df: pd.DataFrame,
    transforms_by_frame: dict[int, dict[str, Any]],
) -> pd.DataFrame:
    """Compensate track coordinates using per-frame camera transforms.

    Preserves raw coordinates (raw_x1..raw_y2) and writes camera-motion-compensated
    x1..y2 so downstream trajectory extraction operates cleanly on stabilized displacement.
    """
    if tracks_df.empty:
        return tracks_df.copy()

    df = tracks_df.copy()
    df["raw_x1"] = df["x1"].astype(float)
    df["raw_y1"] = df["y1"].astype(float)
    df["raw_x2"] = df["x2"].astype(float)
    df["raw_y2"] = df["y2"].astype(float)
    df["raw_center_x"] = 0.5 * (df["raw_x1"] + df["raw_x2"])
    df["raw_center_y"] = 0.5 * (df["raw_y1"] + df["raw_y2"])

    out_parts: list[pd.DataFrame] = []
    for _, grp in df.groupby("track_id", sort=False):
        g = grp.sort_values("frame").copy().reset_index(drop=True)
        frames = g["frame"].to_numpy(dtype=int)
        rx = g["raw_center_x"].to_numpy(dtype=np.float64)
        ry = g["raw_center_y"].to_numpy(dtype=np.float64)
        bw = (g["raw_x2"] - g["raw_x1"]).to_numpy(dtype=np.float64)
        bh = (g["raw_y2"] - g["raw_y1"]).to_numpy(dtype=np.float64)

        cx_comp = np.zeros_like(rx)
        cy_comp = np.zeros_like(ry)
        ego_conf = np.zeros_like(rx)

        cx_comp[0] = rx[0]
        cy_comp[0] = ry[0]
        ego_conf[0] = float(transforms_by_frame.get(frames[0], {}).get("transform_confidence", 1.0))

        for i in range(1, len(g)):
            est = transforms_by_frame.get(frames[i])
            if est is None or not est.get("valid", False):
                # Fallback to raw step if transform is unavailable/invalid
                step_dx = rx[i] - rx[i - 1]
                step_dy = ry[i] - ry[i - 1]
                ego_conf[i] = 0.0
            else:
                mat = est["matrix"]
                pred_x, pred_y = _warp_point(mat, rx[i - 1], ry[i - 1])
                step_dx = rx[i] - pred_x
                step_dy = ry[i] - pred_y
                ego_conf[i] = float(est.get("transform_confidence", 0.0))

            cx_comp[i] = cx_comp[i - 1] + step_dx
            cy_comp[i] = cy_comp[i - 1] + step_dy

        g["comp_center_x"] = np.round(cx_comp, 3)
        g["comp_center_y"] = np.round(cy_comp, 3)
        g["x1"] = np.round(cx_comp - 0.5 * bw, 3)
        g["y1"] = np.round(cy_comp - 0.5 * bh, 3)
        g["x2"] = np.round(cx_comp + 0.5 * bw, 3)
        g["y2"] = np.round(cy_comp + 0.5 * bh, 3)
        g["ego_confidence"] = np.round(ego_conf, 4)
        out_parts.append(g)

    out = pd.concat(out_parts, ignore_index=True)
    return out.sort_values(["frame", "track_id"]).reset_index(drop=True)


def compare_ego_motion_ablation(
    raw_tracks_df: pd.DataFrame,
    comp_tracks_df: pd.DataFrame,
    motion_df: pd.DataFrame,
    fps: float = 20.0,
) -> dict[str, Any]:
    """Compare raw (ego-motion OFF) vs compensated (ego-motion ON) trajectory speeds (PRD Section 6 & 30)."""
    traj_off = extract_trajectory_features(raw_tracks_df, fps=fps)
    traj_on = extract_trajectory_features(comp_tracks_df, fps=fps)

    def _stats(tdf: pd.DataFrame) -> dict[str, Any]:
        if tdf.empty:
            return {"mean_speed": 0.0, "median_speed": 0.0, "person_mean_speed": 0.0, "vehicle_mean_speed": 0.0}
        per = tdf[tdf["class"] == "person"]
        veh = tdf[tdf["class"].isin(["car", "truck", "bus", "motorcycle", "bicycle"])]
        return {
            "mean_speed": round(float(tdf["speed"].mean()), 2),
            "median_speed": round(float(tdf["speed"].median()), 2),
            "person_mean_speed": round(float(per["speed"].mean()), 2) if len(per) else 0.0,
            "vehicle_mean_speed": round(float(veh["speed"].mean()), 2) if len(veh) else 0.0,
        }

    return {
        "ego_motion_off": _stats(traj_off),
        "ego_motion_on": _stats(traj_on),
        "mean_transform_confidence": round(float(motion_df["transform_confidence"].mean()), 4)
        if not motion_df.empty
        else 0.0,
        "valid_transform_rate": round(float(motion_df["valid"].mean()), 4)
        if not motion_df.empty
        else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Estimate and apply S2 ego-motion compensation")
    parser.add_argument("--video", required=True, help="Input moving dashcam video")
    parser.add_argument("--tracks", required=True, help="Input tracks.csv")
    parser.add_argument("--out-dir", default=None, help="Output directory (defaults to tracks.csv parent)")
    parser.add_argument("--method", choices=["affine", "homography"], default="affine")
    parser.add_argument("--fps", type=float, default=20.0)
    parser.add_argument("--ablation", action="store_true", help="Compute ego-motion OFF vs ON summary")
    args = parser.parse_args()

    tracks_path = Path(args.tracks)
    out_dir = ensure_dir(args.out_dir if args.out_dir else tracks_path.parent)
    tracks_df = pd.read_csv(tracks_path)

    motion_df, transforms = estimate_camera_motion_sequence(
        video=args.video,
        tracks_df=tracks_df,
        method=args.method,
    )
    comp_df = compensate_tracks(tracks_df, transforms)

    motion_df.to_csv(out_dir / "ego_motion.csv", index=False)
    comp_df.to_csv(out_dir / "tracks_compensated.csv", index=False)

    comp_traj = extract_trajectory_features(comp_df, fps=args.fps)
    comp_traj.to_csv(out_dir / "trajectories_compensated.csv", index=False)

    print(f"Saved ego_motion.csv ({len(motion_df)} rows) and tracks_compensated.csv ({len(comp_df)} rows)")
    if args.ablation:
        ab = compare_ego_motion_ablation(tracks_df, comp_df, motion_df, fps=args.fps)
        write_json(out_dir / "ego_motion_ablation.json", ab)
        print("Ego-motion ablation:", ab)


if __name__ == "__main__":
    main()
