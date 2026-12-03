"""Person-vehicle interaction features computed strictly from track IDs (PRD Section 8).

Never uses identity attributes; associates interactions strictly with track_id pairs.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.io import ensure_dir

VEHICLE_CLASSES = {"bicycle", "car", "motorcycle", "bus", "truck"}


def bbox_distance(box_a: np.ndarray, box_b: np.ndarray) -> float:
    """Compute non-negative minimum Euclidean edge-to-edge distance between two xyxy boxes."""
    ax1, ay1, ax2, ay2 = map(float, box_a)
    bx1, by1, bx2, by2 = map(float, box_b)
    dx = max(0.0, bx1 - ax2, ax1 - bx2)
    dy = max(0.0, by1 - ay2, ay1 - by2)
    return float(np.hypot(dx, dy))


def extract_person_vehicle_interactions(
    tracks_df: pd.DataFrame,
    fps: float = 30.0,
    near_distance_px: float = 80.0,
    around_distance_px: float = 160.0,
    approach_speed_thresh: float = 5.0,
) -> pd.DataFrame:
    """Compute per-frame person-to-nearest-vehicle interaction features.

    All distances are guaranteed >= 0.0 and no unexpected NaNs are produced.
    """
    if fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}")

    output_cols = [
        "frame",
        "person_track_id",
        "nearest_vehicle_id",
        "nearest_vehicle_class",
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
    if tracks_df.empty:
        return pd.DataFrame(columns=output_cols)

    required = {"frame", "track_id", "class", "x1", "y1", "x2", "y2"}
    missing = required - set(tracks_df.columns)
    if missing:
        raise ValueError(f"tracks_df missing required columns: {sorted(missing)}")

    persons = tracks_df[tracks_df["class"] == "person"].copy()
    vehicles = tracks_df[tracks_df["class"].isin(VEHICLE_CLASSES)].copy()
    if persons.empty:
        return pd.DataFrame(columns=output_cols)

    # Index vehicles by frame for fast lookup
    vehicles_by_frame: dict[int, list[tuple[int, str, np.ndarray]]] = {}
    for rec in vehicles[["frame", "track_id", "class", "x1", "y1", "x2", "y2"]].to_dict("records"):
        box = np.array([rec["x1"], rec["y1"], rec["x2"], rec["y2"]], dtype=np.float64)
        vehicles_by_frame.setdefault(int(rec["frame"]), []).append(
            (int(rec["track_id"]), str(rec["class"]), box)
        )

    person_records = (
        persons[["frame", "track_id", "x1", "y1", "x2", "y2"]]
        .sort_values(["track_id", "frame"])
        .to_dict("records")
    )

    per_person_rows: list[dict] = []
    # State per person_track_id
    state: dict[int, dict] = {}

    for rec in person_records:
        frame = int(rec["frame"])
        pid = int(rec["track_id"])
        pbox = np.array([rec["x1"], rec["y1"], rec["x2"], rec["y2"]], dtype=np.float64)
        pcx = 0.5 * (pbox[0] + pbox[2])
        pcy = 0.5 * (pbox[1] + pbox[3])

        st = state.setdefault(
            pid,
            {
                "prev_frame": None,
                "prev_vid": None,
                "prev_dist": None,
                "dwell_near": 0.0,
                "time_around": 0.0,
                "approach_count": 0,
                "retreat_count": 0,
                "motion_state": "neutral",  # "approach" | "retreat" | "neutral"
            },
        )

        dt = (frame - st["prev_frame"]) / fps if st["prev_frame"] is not None else 0.0
        dt = max(dt, 1.0 / fps) if st["prev_frame"] is not None else 0.0

        veh_list = vehicles_by_frame.get(frame, [])
        if not veh_list:
            nearest_vid = -1
            nearest_vcls = "none"
            min_edge_dist = 0.0
            min_center_dist = 0.0
            dist_change = 0.0
            app_speed = 0.0
            ret_speed = 0.0
            is_near = 0
            st["motion_state"] = "neutral"
            st["prev_vid"] = None
            st["prev_dist"] = None
        else:
            best = None
            for vid, vcls, vbox in veh_list:
                edge_d = bbox_distance(pbox, vbox)
                vcx = 0.5 * (vbox[0] + vbox[2])
                vcy = 0.5 * (vbox[1] + vbox[3])
                ctr_d = float(np.hypot(pcx - vcx, pcy - vcy))
                if best is None or (edge_d, ctr_d) < (best[0], best[1]):
                    best = (edge_d, ctr_d, vid, vcls)

            assert best is not None
            min_edge_dist, min_center_dist, nearest_vid, nearest_vcls = best

            if st["prev_vid"] == nearest_vid and st["prev_dist"] is not None and dt > 0:
                dist_change = min_edge_dist - st["prev_dist"]
                app_speed = max(0.0, -dist_change / dt)
                ret_speed = max(0.0, dist_change / dt)
            else:
                dist_change = 0.0
                app_speed = 0.0
                ret_speed = 0.0

            is_near = int(min_edge_dist <= near_distance_px)
            if is_near and dt > 0:
                st["dwell_near"] += dt
            if min_edge_dist <= around_distance_px and dt > 0:
                st["time_around"] += dt

            if app_speed >= approach_speed_thresh:
                if st["motion_state"] != "approach":
                    st["approach_count"] += 1
                    st["motion_state"] = "approach"
            elif ret_speed >= approach_speed_thresh:
                if st["motion_state"] != "retreat":
                    st["retreat_count"] += 1
                    st["motion_state"] = "retreat"
            else:
                st["motion_state"] = "neutral"

            st["prev_vid"] = nearest_vid
            st["prev_dist"] = min_edge_dist

        st["prev_frame"] = frame

        per_person_rows.append(
            {
                "frame": frame,
                "person_track_id": pid,
                "nearest_vehicle_id": nearest_vid,
                "nearest_vehicle_class": nearest_vcls,
                "person_vehicle_distance": round(float(min_edge_dist), 3),
                "center_distance": round(float(min_center_dist), 3),
                "distance_change": round(float(dist_change), 3),
                "approach_speed": round(float(app_speed), 3),
                "retreat_speed": round(float(ret_speed), 3),
                "is_near_vehicle": is_near,
                "dwell_time_near_vehicle": round(float(st["dwell_near"]), 3),
                "time_spent_around_vehicle": round(float(st["time_around"]), 3),
                "repeated_approach_count": int(st["approach_count"]),
                "repeated_retreat_count": int(st["retreat_count"]),
            }
        )

    out = pd.DataFrame(per_person_rows, columns=output_cols)
    return out.sort_values(["frame", "person_track_id"]).reset_index(drop=True)


def summarize_interactions(interactions_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize interaction start/end and counts per (person_track_id, vehicle_track_id)."""
    cols = [
        "person_track_id",
        "nearest_vehicle_id",
        "nearest_vehicle_class",
        "interaction_start_frame",
        "interaction_end_frame",
        "min_distance",
        "max_dwell_time_near_vehicle",
        "max_time_around_vehicle",
        "repeated_approach_count",
        "repeated_retreat_count",
    ]
    if interactions_df.empty:
        return pd.DataFrame(columns=cols)

    valid = interactions_df[interactions_df["nearest_vehicle_id"] >= 0]
    if valid.empty:
        return pd.DataFrame(columns=cols)

    summary = (
        valid.groupby(["person_track_id", "nearest_vehicle_id"], as_index=False)
        .agg(
            nearest_vehicle_class=("nearest_vehicle_class", "first"),
            interaction_start_frame=("frame", "min"),
            interaction_end_frame=("frame", "max"),
            min_distance=("person_vehicle_distance", "min"),
            max_dwell_time_near_vehicle=("dwell_time_near_vehicle", "max"),
            max_time_around_vehicle=("time_spent_around_vehicle", "max"),
            repeated_approach_count=("repeated_approach_count", "max"),
            repeated_retreat_count=("repeated_retreat_count", "max"),
        )
    )
    return summary[cols]


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract person-vehicle interactions from tracks.csv")
    parser.add_argument("--tracks", required=True, help="Path to tracks.csv")
    parser.add_argument("--out", default=None, help="Output interactions.csv path")
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--near-distance-px", type=float, default=80.0)
    parser.add_argument("--around-distance-px", type=float, default=160.0)
    args = parser.parse_args()

    tracks_path = Path(args.tracks)
    out_path = Path(args.out) if args.out else tracks_path.parent / "interactions.csv"
    ensure_dir(out_path.parent)

    tracks_df = pd.read_csv(tracks_path)
    inter_df = extract_person_vehicle_interactions(
        tracks_df,
        fps=args.fps,
        near_distance_px=args.near_distance_px,
        around_distance_px=args.around_distance_px,
    )
    inter_df.to_csv(out_path, index=False)
    print(f"Saved {len(inter_df)} interaction rows to {out_path}")


if __name__ == "__main__":
    main()
