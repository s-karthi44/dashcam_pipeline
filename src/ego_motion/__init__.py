"""Ego-motion estimation and trajectory coordinate compensation for S2 moving dashcams."""

from .compensation import (
    build_background_mask,
    compare_ego_motion_ablation,
    compensate_tracks,
    estimate_camera_motion_sequence,
    estimate_frame_transform,
    main,
)

__all__ = [
    "build_background_mask",
    "compare_ego_motion_ablation",
    "compensate_tracks",
    "estimate_camera_motion_sequence",
    "estimate_frame_transform",
    "main",
]
