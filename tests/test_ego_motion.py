"""Unit tests for S2 Lucas-Kanade + RANSAC ego-motion compensation (PRD Section 6)."""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.ego_motion import (
    build_background_mask,
    compare_ego_motion_ablation,
    compensate_tracks,
    estimate_camera_motion_sequence,
    estimate_frame_transform,
)


def _textured_scene(h: int = 240, w: int = 320, shift_x: float = 0.0, shift_y: float = 0.0) -> np.ndarray:
    rng = np.random.default_rng(123)
    base = np.zeros((h + 80, w + 80, 3), dtype=np.uint8)
    for _ in range(120):
        cx = int(rng.integers(10, w + 70))
        cy = int(rng.integers(10, h + 70))
        col = tuple(int(c) for c in rng.integers(80, 240, size=3))
        cv2.circle(base, (cx, cy), int(rng.integers(3, 8)), col, -1)
    M = np.float32([[1, 0, shift_x - 40], [0, 1, shift_y - 40]])
    return cv2.warpAffine(base, M, (w, h))


def test_background_mask_excludes_foreground_boxes() -> None:
    mask = build_background_mask(100, 120, boxes_xyxy=[[30, 30, 50, 60]], box_margin=5, border_ignore=5)
    assert mask[45, 40] == 0
    assert mask[26, 26] == 0
    assert mask[0, 0] == 0
    assert mask[80, 90] == 255


def test_estimate_frame_transform_recovers_camera_pan() -> None:
    f0 = _textured_scene(shift_x=0.0, shift_y=0.0)
    # Camera pans left -> scene pixels shift +8 px right, +3 px down
    f1 = _textured_scene(shift_x=8.0, shift_y=3.0)
    g0 = cv2.cvtColor(f0, cv2.COLOR_BGR2GRAY)
    g1 = cv2.cvtColor(f1, cv2.COLOR_BGR2GRAY)

    est = estimate_frame_transform(g0, g1, prev_boxes_xyxy=[[120, 80, 170, 150]], method="affine")
    assert est["valid"] is True
    assert est["transform_confidence"] > 0.3
    assert np.isclose(est["dx_cam"], 8.0, atol=1.0)
    assert np.isclose(est["dy_cam"], 3.0, atol=1.0)


def test_compensate_tracks_removes_camera_motion_from_stationary_object(tmp_path: Path) -> None:
    video_path = tmp_path / "pan.mp4"
    vw = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 240))
    rows = []
    for f in range(6):
        dx = f * 6.0
        frame = _textured_scene(shift_x=dx, shift_y=0.0)
        vw.write(frame)
        # Parked car at world anchor x=100 shifts +dx in raw camera pixels
        rows.append(
            {
                "frame": f,
                "track_id": 1,
                "class": "car",
                "confidence": 0.9,
                "x1": 100.0 + dx,
                "y1": 100.0,
                "x2": 160.0 + dx,
                "y2": 150.0,
                "blur_score": 100.0,
            }
        )
    vw.release()
    tracks_df = pd.DataFrame(rows)

    motion_df, transforms = estimate_camera_motion_sequence(video_path, tracks_df)
    comp_df = compensate_tracks(tracks_df, transforms)
    ab = compare_ego_motion_ablation(tracks_df, comp_df, motion_df, fps=10.0)

    assert ab["valid_transform_rate"] > 0.8
    # Raw parked car appears moving at ~60 px/s; compensated speed drops sharply
    assert ab["ego_motion_off"]["vehicle_mean_speed"] > 40.0
    assert ab["ego_motion_on"]["vehicle_mean_speed"] < 15.0
