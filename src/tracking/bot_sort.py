"""BoT-SORT tracker wrapper (optional comparison tracker, especially for S2)."""

from __future__ import annotations

from typing import Any

from .byte_track import UltralyticsTrackerWrapper


class BoTSORTWrapper(UltralyticsTrackerWrapper):
    """BoT-SORT tracker wrapper reusing the shared Ultralytics adapter."""

    def __init__(self, frame_rate: int = 30, tracker: Any | None = None) -> None:
        super().__init__(cfg_filename="botsort.yaml", frame_rate=frame_rate, tracker=tracker)
