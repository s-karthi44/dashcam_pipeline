"""Track quality and evaluation metric helpers."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def compute_track_quality(
    tracks_df: pd.DataFrame,
    short_track_threshold: int = 5,
    gt_tracks_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Compute PRD FR-05 track quality diagnostics from tracks.csv DataFrame.

    Checks:
      - unique track counts & tracks by class
      - short tracks (length < short_track_threshold)
      - fragmentation events (frame gaps within the same track_id)
      - lost tracks (tracks ending before the final frame of the run)
      - duplicate IDs (same track_id appearing more than once in a frame)
      - id_switches (requires ground truth mapping; None if gt_tracks_df is omitted)
    """
    if tracks_df.empty:
        return {
            "total_tracks": 0,
            "tracks_by_class": {},
            "short_tracks": 0,
            "fragmentation_events": 0,
            "fragmented_tracks": 0,
            "lost_tracks": 0,
            "duplicate_ids": 0,
            "mean_track_length": 0.0,
            "median_track_length": 0.0,
            "id_switches": 0 if gt_tracks_df is not None else None,
        }

    required = {"frame", "track_id", "class"}
    missing = required - set(tracks_df.columns)
    if missing:
        raise ValueError(f"tracks_df missing required columns: {sorted(missing)}")

    # Duplicate IDs within the same frame
    dup_mask = tracks_df.duplicated(subset=["frame", "track_id"], keep=False)
    duplicate_ids = int(dup_mask.sum())

    max_frame = int(tracks_df["frame"].max())
    grouped = tracks_df.groupby("track_id", sort=False)

    lengths: list[int] = []
    short_tracks = 0
    fragmentation_events = 0
    fragmented_tracks = 0
    lost_tracks = 0
    tracks_by_class: dict[str, int] = {}

    # Estimate typical frame step from observed frames to handle stride > 1
    unique_frames = np.sort(tracks_df["frame"].unique())
    if len(unique_frames) > 1:
        diffs = np.diff(unique_frames)
        step = int(np.min(diffs[diffs > 0])) if np.any(diffs > 0) else 1
    else:
        step = 1

    for _, grp in grouped:
        frames = np.sort(grp["frame"].unique())
        length = int(len(frames))
        lengths.append(length)

        cls_name = str(grp["class"].iloc[0])
        tracks_by_class[cls_name] = tracks_by_class.get(cls_name, 0) + 1

        if length < short_track_threshold:
            short_tracks += 1

        if len(frames) > 1:
            gaps = np.sum(np.diff(frames) > step)
            if gaps > 0:
                fragmentation_events += int(gaps)
                fragmented_tracks += 1

        if int(frames[-1]) < max_frame:
            lost_tracks += 1

    id_switches: int | None = None
    if gt_tracks_df is not None:
        id_switches = 0  # Placeholder until GT-matching evaluation is wired in Phase 2/3

    return {
        "total_tracks": len(lengths),
        "tracks_by_class": tracks_by_class,
        "short_tracks": short_tracks,
        "fragmentation_events": fragmentation_events,
        "fragmented_tracks": fragmented_tracks,
        "lost_tracks": lost_tracks,
        "duplicate_ids": duplicate_ids,
        "mean_track_length": round(float(np.mean(lengths)), 2),
        "median_track_length": round(float(np.median(lengths)), 2),
        "id_switches": id_switches,
    }
