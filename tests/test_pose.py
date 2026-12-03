"""Unit tests for YOLO-Pose gating, fallback, and kinematic features (PRD Section 9, 10, 28)."""

import numpy as np

from src.pose import YOLOPoseEstimator, keypoints_to_kinematics


def _make_coco_keypoints(wrist_x: float = 200.0, wrist_y: float = 160.0, conf: float = 0.9):
    kxy = np.zeros((17, 2), dtype=np.float32)
    kconf = np.full((17,), conf, dtype=np.float32)
    # Upright torso + extended right arm
    kxy[0] = [150.0, 110.0]   # nose
    kxy[5] = [135.0, 140.0]   # left_shoulder
    kxy[6] = [165.0, 140.0]   # right_shoulder
    kxy[7] = [125.0, 170.0]   # left_elbow
    kxy[8] = [180.0, 155.0]   # right_elbow
    kxy[9] = [120.0, 195.0]   # left_wrist
    kxy[10] = [wrist_x, wrist_y]  # right_wrist
    kxy[11] = [140.0, 210.0]  # left_hip
    kxy[12] = [160.0, 210.0]  # right_hip
    return kxy, kconf


def test_pose_gating_falls_back_for_small_box_and_low_conf() -> None:
    track_rows = [
        # Too small (height=40 < 80)
        {"frame": 0, "track_id": 1, "x1": 10.0, "y1": 10.0, "x2": 40.0, "y2": 50.0},
        # Large box, but low keypoint confidence
        {"frame": 0, "track_id": 2, "x1": 100.0, "y1": 100.0, "x2": 180.0, "y2": 260.0},
    ]
    kxy_low, kconf_low = _make_coco_keypoints(conf=0.15)
    preds = {
        0: (
            np.array([[100.0, 100.0, 180.0, 260.0]], dtype=np.float32),
            np.array([kxy_low], dtype=np.float32),
            np.array([kconf_low], dtype=np.float32),
        )
    }

    df, raw = keypoints_to_kinematics(
        track_rows,
        preds,
        min_box_height=80.0,
        min_keypoint_confidence=0.40,
        save_raw_keypoints=True,
    )
    assert len(df) == 2
    assert (df["pose_usable"] == 0).all()
    assert (df["arm_extension"] == 0.0).all()
    assert (df["hand_to_vehicle_distance"] == 0.0).all()
    assert raw == []


def test_pose_kinematics_and_hand_to_vehicle_distance() -> None:
    track_rows = [
        {"frame": 0, "track_id": 1, "x1": 110.0, "y1": 100.0, "x2": 190.0, "y2": 260.0},
        {"frame": 1, "track_id": 1, "x1": 110.0, "y1": 100.0, "x2": 190.0, "y2": 260.0},
    ]
    kxy0, kconf0 = _make_coco_keypoints(wrist_x=195.0, wrist_y=160.0, conf=0.90)
    kxy1, kconf1 = _make_coco_keypoints(wrist_x=225.0, wrist_y=160.0, conf=0.90)
    preds = {
        0: (
            np.array([[110.0, 100.0, 190.0, 260.0]], dtype=np.float32),
            np.array([kxy0], dtype=np.float32),
            np.array([kconf0], dtype=np.float32),
        ),
        1: (
            np.array([[110.0, 100.0, 190.0, 260.0]], dtype=np.float32),
            np.array([kxy1], dtype=np.float32),
            np.array([kconf1], dtype=np.float32),
        ),
    }
    vehicle_boxes = {
        0: [np.array([235.0, 120.0, 350.0, 240.0])],
        1: [np.array([235.0, 120.0, 350.0, 240.0])],
    }

    df, raw = keypoints_to_kinematics(
        track_rows,
        preds,
        vehicle_boxes_by_frame=vehicle_boxes,
        fps=10.0,
        min_box_height=80.0,
        min_keypoint_confidence=0.40,
        save_raw_keypoints=True,
    )
    assert len(df) == 2
    assert (df["pose_usable"] == 1).all()
    assert df.loc[1, "right_wrist_velocity"] > 0.0
    assert df.loc[1, "arm_extension"] > 0.0
    assert df.loc[1, "hand_to_vehicle_distance"] == 10.0  # 235 - 225
    assert df.loc[0, "hand_to_vehicle_distance"] >= 0.0
    assert df.loc[0, "body_bend"] < 15.0  # upright torso
    assert len(raw) == 2


def test_disabled_pose_estimator_returns_empty_predictions() -> None:
    est = YOLOPoseEstimator(enabled=False)
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    b, kxy, kc = est.predict_frame(frame)
    assert b.shape == (0, 4)
    assert kxy.shape == (0, 17, 2)
    assert kc.shape == (0, 17)
