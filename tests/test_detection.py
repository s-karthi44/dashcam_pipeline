"""Unit tests for the YOLO detection wrapper (PRD Section 28)."""

from types import SimpleNamespace

import numpy as np
import pytest

from src.detection import YOLODetector


class _FakeTensor:
    def __init__(self, arr: np.ndarray) -> None:
        self._arr = np.asarray(arr, dtype=np.float32)

    def cpu(self) -> "_FakeTensor":
        return self

    def numpy(self) -> np.ndarray:
        return self._arr


class _FakeBoxes:
    def __init__(self, xyxy: np.ndarray, conf: np.ndarray, cls: np.ndarray) -> None:
        self.xyxy = _FakeTensor(xyxy)
        self.conf = _FakeTensor(conf)
        self.cls = _FakeTensor(cls)

    def __len__(self) -> int:
        return int(len(self.conf._arr))


class _FakeYOLOModel:
    names = {0: "person", 2: "car"}

    def __init__(self, empty: bool = False) -> None:
        self.empty = empty

    def predict(self, frame, **kwargs):
        if self.empty:
            boxes = _FakeBoxes(np.zeros((0, 4)), np.zeros((0,)), np.zeros((0,)))
        else:
            boxes = _FakeBoxes(
                xyxy=np.array([[10.0, 20.0, 60.0, 120.0], [100.0, 40.0, 220.0, 140.0]]),
                conf=np.array([0.88, 0.74]),
                cls=np.array([0.0, 2.0]),
            )
        return [SimpleNamespace(boxes=boxes)]


def test_detector_returns_valid_boxes() -> None:
    detector = YOLODetector(model=_FakeYOLOModel())
    frame = np.zeros((180, 240, 3), dtype=np.uint8)
    res = detector.predict(frame)

    assert len(res) == 2
    assert res.xyxy.shape == (2, 4)
    assert res.conf.shape == (2,)
    assert res.cls.shape == (2,)
    assert np.all(res.xyxy[:, 2] > res.xyxy[:, 0])
    assert np.all(res.xyxy[:, 3] > res.xyxy[:, 1])
    assert np.all((res.conf >= 0.0) & (res.conf <= 1.0))


def test_detector_empty_frame_boxes() -> None:
    detector = YOLODetector(model=_FakeYOLOModel(empty=True))
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    res = detector.predict(frame)
    assert len(res) == 0
    assert res.xyxy.shape == (0, 4)


def test_detector_rejects_invalid_frame() -> None:
    detector = YOLODetector(model=_FakeYOLOModel())
    with pytest.raises(ValueError):
        detector.predict(np.zeros((100, 100), dtype=np.uint8))


def test_detector_missing_explicit_weights_raises() -> None:
    pytest.importorskip("ultralytics")
    with pytest.raises(FileNotFoundError):
        YOLODetector(weights="models/detector/nonexistent_weights.pt")
