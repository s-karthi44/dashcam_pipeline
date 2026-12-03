"""ByteTrack wrapper and shared Ultralytics tracker adapter."""

from __future__ import annotations

from typing import Any

import numpy as np


class DetectionBatch:
    """Minimal object matching the attributes Ultralytics trackers read in update()."""

    def __init__(self, xyxy: np.ndarray, conf: np.ndarray, cls: np.ndarray) -> None:
        self.xyxy = np.asarray(xyxy, dtype=np.float32).reshape(-1, 4)
        self.conf = np.asarray(conf, dtype=np.float32).reshape(-1)
        self.cls = np.asarray(cls, dtype=np.float32).reshape(-1)
        xywh = self.xyxy.copy()
        if len(xywh):
            xywh[:, 0] = (self.xyxy[:, 0] + self.xyxy[:, 2]) / 2.0
            xywh[:, 1] = (self.xyxy[:, 1] + self.xyxy[:, 3]) / 2.0
            xywh[:, 2] = self.xyxy[:, 2] - self.xyxy[:, 0]
            xywh[:, 3] = self.xyxy[:, 3] - self.xyxy[:, 1]
        self.xywh = xywh

    def __len__(self) -> int:
        return int(len(self.conf))

    def __getitem__(self, idx: Any) -> "DetectionBatch":
        return DetectionBatch(self.xyxy[idx], self.conf[idx], self.cls[idx])


def _load_ultralytics_tracker(cfg_filename: str, frame_rate: int) -> Any:
    """Instantiate an Ultralytics tracker with version-compatible frame_rate handling."""
    from ultralytics.cfg import get_cfg  # noqa: F401
    from ultralytics.trackers.bot_sort import BOTSORT
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.utils import ROOT, IterableSimpleNamespace, YAML

    cfg = YAML.load(ROOT / "cfg" / "trackers" / cfg_filename)
    args = IterableSimpleNamespace(**cfg)
    tracker_cls = BOTSORT if "botsort" in cfg_filename else BYTETracker
    try:
        return tracker_cls(args=args, frame_rate=frame_rate)
    except TypeError:
        return tracker_cls(args=args)


class UltralyticsTrackerWrapper:
    """Shared wrapper around Ultralytics multi-object trackers."""

    def __init__(self, cfg_filename: str, frame_rate: int = 30, tracker: Any | None = None) -> None:
        self.cfg_filename = cfg_filename
        self.frame_rate = max(1, int(frame_rate))
        self.tracker = tracker if tracker is not None else _load_ultralytics_tracker(
            cfg_filename, self.frame_rate
        )

    def update(
        self,
        xyxy: np.ndarray,
        conf: np.ndarray,
        cls: np.ndarray,
        frame: np.ndarray,
    ) -> np.ndarray:
        """Update tracker state with current frame detections.

        Returns ndarray of shape (N, >=7): x1, y1, x2, y2, track_id, score, cls[, ...].
        """
        det = DetectionBatch(xyxy, conf, cls)
        tracks = self.tracker.update(det, frame)
        if tracks is None or len(tracks) == 0:
            return np.zeros((0, 7), dtype=np.float32)
        return np.asarray(tracks, dtype=np.float32)


class ByteTrackWrapper(UltralyticsTrackerWrapper):
    """Primary ByteTrack tracker wrapper (PRD FR-05)."""

    def __init__(self, frame_rate: int = 30, tracker: Any | None = None) -> None:
        super().__init__(cfg_filename="bytetrack.yaml", frame_rate=frame_rate, tracker=tracker)
