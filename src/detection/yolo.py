"""YOLOv8 object detection wrapper for dashcam person and vehicle classes."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.utils.io import resolve_path

# COCO IDs: person, bicycle, car, motorcycle, bus, truck
DEFAULT_CLASSES = [0, 1, 2, 3, 5, 7]


@dataclass
class DetectionResult:
    """Standardized per-frame detection arrays."""

    xyxy: np.ndarray
    conf: np.ndarray
    cls: np.ndarray

    def __len__(self) -> int:
        return int(len(self.conf))


class YOLODetector:
    """Reusable Ultralytics YOLO detector wrapper."""

    def __init__(
        self,
        weights: str | Path = "models/detector/yolov8n.pt",
        conf: float = 0.25,
        imgsz: int = 960,
        classes: list[int] | None = None,
        device: str | int | None = None,
        model: Any | None = None,
    ) -> None:
        self.conf = float(conf)
        self.imgsz = int(imgsz)
        self.classes = list(classes) if classes is not None else list(DEFAULT_CLASSES)
        self.device = device

        if model is not None:
            self.weights = Path(weights)
            self.model = model
        else:
            from ultralytics import YOLO

            resolved = resolve_path(weights)
            weights_str = str(weights)
            # Fail explicitly if an explicit path with directories does not exist
            if ("/" in weights_str or "\\" in weights_str) and not resolved.exists():
                raise FileNotFoundError(f"Detector weights not found: {weights}")
            self.weights = resolved
            self.model = YOLO(str(resolved if resolved.exists() else weights))

        self.names: dict[int, str] = getattr(
            self.model,
            "names",
            {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"},
        )

    def predict(
        self,
        frame: np.ndarray,
        conf: float | None = None,
        imgsz: int | None = None,
        classes: list[int] | None = None,
        device: str | int | None = None,
    ) -> DetectionResult:
        """Run object detection on a single BGR uint8 frame."""
        if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("Expected BGR 3-channel frame for detection.")

        res = self.model.predict(
            frame,
            conf=self.conf if conf is None else float(conf),
            imgsz=self.imgsz if imgsz is None else int(imgsz),
            classes=self.classes if classes is None else list(classes),
            verbose=False,
            device=self.device if device is None else device,
        )[0]

        boxes = res.boxes
        if boxes is None or len(boxes) == 0:
            return DetectionResult(
                xyxy=np.zeros((0, 4), dtype=np.float32),
                conf=np.zeros((0,), dtype=np.float32),
                cls=np.zeros((0,), dtype=np.float32),
            )

        xyxy = boxes.xyxy.cpu().numpy().astype(np.float32)
        cf = boxes.conf.cpu().numpy().astype(np.float32)
        cl = boxes.cls.cpu().numpy().astype(np.float32)
        return DetectionResult(xyxy=xyxy, conf=cf, cls=cl)
