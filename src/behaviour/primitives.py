"""Observable behaviour primitive indicators (PRD Section 11 & 18).

Models observable movement and person-vehicle proximity primitives only.
Never infers criminal intent or labels a person as a thief.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

BEHAVIOUR_PRIMITIVES = (
    "approach",
    "retreat",
    "prolonged_stay",
    "repeated_approach_retreat",
    "movement_around_vehicle",
    "reaching_toward_vehicle",
    "stopping_near_vehicle",
    "leaving_after_interaction",
)


def compute_window_primitives(
    win_df: pd.DataFrame,
    near_stay_seconds: float = 3.0,
    approach_speed_thresh: float = 10.0,
    retreat_speed_thresh: float = 10.0,
    around_dir_change_thresh: float = 1.5,
    arm_ext_thresh: float = 0.25,
    hand_veh_dist_thresh: float = 40.0,
) -> dict[str, int]:
    """Compute binary observable behaviour primitive indicators for a temporal window."""
    if win_df.empty:
        return {f"prim_{name}": 0 for name in BEHAVIOUR_PRIMITIVES}

    has_vehicle = (
        (win_df["nearest_vehicle_id"] >= 0).any()
        if "nearest_vehicle_id" in win_df.columns
        else False
    )

    max_app_speed = float(win_df["approach_speed"].max()) if "approach_speed" in win_df.columns else 0.0
    max_ret_speed = float(win_df["retreat_speed"].max()) if "retreat_speed" in win_df.columns else 0.0
    near_frac = float(win_df["is_near_vehicle"].mean()) if "is_near_vehicle" in win_df.columns else 0.0
    max_dwell_near = (
        float(win_df["dwell_time_near_vehicle"].max())
        if "dwell_time_near_vehicle" in win_df.columns
        else 0.0
    )
    app_count = (
        int(win_df["repeated_approach_count"].max() - win_df["repeated_approach_count"].min())
        if "repeated_approach_count" in win_df.columns
        else 0
    )
    ret_count = (
        int(win_df["repeated_retreat_count"].max() - win_df["repeated_retreat_count"].min())
        if "repeated_retreat_count" in win_df.columns
        else 0
    )
    total_abs_dir_change = (
        float(np.abs(win_df["direction_change"]).sum())
        if "direction_change" in win_df.columns
        else 0.0
    )
    max_dwell = float(win_df["dwell_time"].max()) if "dwell_time" in win_df.columns else 0.0

    # Pose-gated reaching check
    pose_usable_any = bool((win_df["pose_usable"] > 0).any()) if "pose_usable" in win_df.columns else False
    reaching = 0
    if pose_usable_any and has_vehicle:
        usable_rows = win_df[win_df["pose_usable"] > 0]
        if "nearest_vehicle_id" in usable_rows.columns:
            usable_rows = usable_rows[usable_rows["nearest_vehicle_id"] >= 0]
        if not usable_rows.empty:
            max_arm = float(usable_rows["arm_extension"].max())
            min_hand_dist = float(usable_rows["hand_to_vehicle_distance"].min())
            if max_arm >= arm_ext_thresh and min_hand_dist <= hand_veh_dist_thresh:
                reaching = 1

    approach = int(has_vehicle and max_app_speed >= approach_speed_thresh)
    retreat = int(has_vehicle and max_ret_speed >= retreat_speed_thresh)
    prolonged_stay = int(has_vehicle and max_dwell_near >= near_stay_seconds)
    repeated_app_ret = int(has_vehicle and (app_count >= 1 and ret_count >= 1))
    movement_around = int(
        has_vehicle and near_frac > 0.25 and total_abs_dir_change >= around_dir_change_thresh
    )
    stopping_near = int(has_vehicle and near_frac > 0.25 and max_dwell >= 1.0)

    # Leaving after interaction: started near vehicle, ended further away with retreat speed
    leaving_after = 0
    if has_vehicle and "is_near_vehicle" in win_df.columns and len(win_df) >= 2:
        first_half_near = bool((win_df["is_near_vehicle"].iloc[: len(win_df) // 2] > 0).any())
        end_not_near = int(win_df["is_near_vehicle"].iloc[-1]) == 0
        if first_half_near and end_not_near and retreat:
            leaving_after = 1

    return {
        "prim_approach": approach,
        "prim_retreat": retreat,
        "prim_prolonged_stay": prolonged_stay,
        "prim_repeated_approach_retreat": repeated_app_ret,
        "prim_movement_around_vehicle": movement_around,
        "prim_reaching_toward_vehicle": reaching,
        "prim_stopping_near_vehicle": stopping_near,
        "prim_leaving_after_interaction": leaving_after,
    }


def extract_evidence_tags(row: dict[str, Any] | pd.Series) -> list[str]:
    """Return human-readable observable evidence tags active for a window."""
    tags: list[str] = []
    for name in BEHAVIOUR_PRIMITIVES:
        val = row.get(f"prim_{name}", 0) if isinstance(row, dict) else getattr(row, f"prim_{name}", 0)
        if val is not None and not pd.isna(val) and float(val) > 0:
            tags.append(name)
    return tags
