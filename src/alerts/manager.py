"""Alert generation (alerts.jsonl) and evidence video clip saver (PRD Section 21 & 33)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2

from src.risk.scoring import RISK_NOTICE, risk_level_from_score
from src.utils.io import ensure_dir


def save_alert_clip(
    video_path: str | Path | None,
    out_clip_path: str | Path,
    start_frame: int,
    end_frame: int,
    pre_frames: int = 15,
    post_frames: int = 15,
) -> str | None:
    """Save a short MP4 video clip around the alert window, or return None if unavailable."""
    if video_path is None:
        return None
    src = Path(video_path)
    if not src.exists():
        return None

    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        return None

    fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or (end_frame + post_frames + 1)

    s_f = max(0, int(start_frame) - int(pre_frames))
    e_f = min(total - 1, int(end_frame) + int(post_frames))
    if e_f < s_f:
        cap.release()
        return None

    clip_path = Path(out_clip_path)
    ensure_dir(clip_path.parent)
    writer = cv2.VideoWriter(str(clip_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    cap.set(cv2.CAP_PROP_POS_FRAMES, s_f)
    written = 0
    for _ in range(s_f, e_f + 1):
        ok, frame = cap.read()
        if not ok:
            break
        writer.write(frame)
        written += 1

    cap.release()
    writer.release()
    return str(clip_path) if written > 0 else None


class AlertManager:
    """Manages PRD Section 21 alert records (alerts.jsonl) and saved evidence clips."""

    def __init__(self, out_dir: str | Path, source_video: str | Path | None = None) -> None:
        self.out_dir = ensure_dir(out_dir)
        self.clips_dir = ensure_dir(self.out_dir / "clips")
        self.alerts_path = self.out_dir / "alerts.jsonl"
        self.source_video = Path(source_video) if source_video else None

    def emit_alert(
        self,
        person_id: int,
        risk_score: float,
        evidence: list[str],
        bbox: list[float] | tuple[float, float, float, float],
        window_start: int,
        window_end: int,
        timestamp: str | None = None,
        save_clip: bool = True,
        pre_frames: int = 15,
        post_frames: int = 15,
    ) -> dict[str, Any]:
        """Build, validate, log to alerts.jsonl, and return a PRD Section 21 alert record."""
        if len(bbox) != 4:
            raise ValueError(f"Expected bbox of length 4 [x1, y1, x2, y2], got {bbox}")

        score = round(float(max(0.0, min(100.0, risk_score))), 2)
        level = risk_level_from_score(score)
        ts = timestamp or datetime.now(timezone.utc).isoformat()

        clip_file: str | None = None
        if save_clip and self.source_video is not None:
            clip_target = self.clips_dir / f"alert_person_{int(person_id)}_f{int(window_start)}_{int(window_end)}.mp4"
            clip_file = save_alert_clip(
                video_path=self.source_video,
                out_clip_path=clip_target,
                start_frame=window_start,
                end_frame=window_end,
                pre_frames=pre_frames,
                post_frames=post_frames,
            )

        record = {
            "timestamp": ts,
            "person_id": int(person_id),
            "risk_score": score,
            "level": level,
            "evidence": list(evidence),
            "bbox": [round(float(v), 2) for v in bbox],
            "window_start": int(window_start),
            "window_end": int(window_end),
            "video_clip": clip_file,
            "human_review_required": True,
            "notice": RISK_NOTICE,
        }

        with self.alerts_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        return record
