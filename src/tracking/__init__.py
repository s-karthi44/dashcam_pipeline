"""Multi-object tracking modules and factory."""

from __future__ import annotations

from .bot_sort import BoTSORTWrapper
from .byte_track import ByteTrackWrapper, DetectionBatch, UltralyticsTrackerWrapper

TRACKER_TYPES = ("bytetrack", "botsort")


def create_tracker(
    tracker_type: str = "bytetrack",
    frame_rate: int = 30,
) -> UltralyticsTrackerWrapper:
    """Create a configured tracker instance."""
    key = tracker_type.lower().strip()
    if key == "bytetrack":
        return ByteTrackWrapper(frame_rate=frame_rate)
    if key == "botsort":
        return BoTSORTWrapper(frame_rate=frame_rate)
    raise ValueError(f"Unknown tracker type '{tracker_type}'. Choose from: {TRACKER_TYPES}")


__all__ = [
    "TRACKER_TYPES",
    "BoTSORTWrapper",
    "ByteTrackWrapper",
    "DetectionBatch",
    "UltralyticsTrackerWrapper",
    "create_tracker",
]
