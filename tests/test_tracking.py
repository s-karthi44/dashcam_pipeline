"""Unit tests for tracking wrappers and track quality metrics (PRD Section 28)."""

import numpy as np
import pandas as pd
import pytest

from src.tracking import DetectionBatch, create_tracker
from src.utils.metrics import compute_track_quality


def test_detection_batch_xywh_and_indexing() -> None:
    xyxy = np.array([[10.0, 20.0, 50.0, 100.0], [100.0, 10.0, 140.0, 50.0]], dtype=np.float32)
    conf = np.array([0.9, 0.8], dtype=np.float32)
    cls = np.array([0.0, 2.0], dtype=np.float32)
    batch = DetectionBatch(xyxy, conf, cls)

    assert len(batch) == 2
    assert np.allclose(batch.xywh[0], [30.0, 60.0, 40.0, 80.0])
    sub = batch[np.array([True, False])]
    assert len(sub) == 1


def test_compute_track_quality_diagnostics() -> None:
    df = pd.DataFrame(
        [
            # Track 1: persistent across frames 0..5
            *[
                {"frame": f, "track_id": 1, "class": "person"}
                for f in range(6)
            ],
            # Track 2: short + fragmented + lost before frame 5 + duplicate on frame 3
            {"frame": 0, "track_id": 2, "class": "car"},
            {"frame": 3, "track_id": 2, "class": "car"},
            {"frame": 3, "track_id": 2, "class": "car"},
        ]
    )
    q = compute_track_quality(df, short_track_threshold=5)
    assert q["total_tracks"] == 2
    assert q["tracks_by_class"] == {"person": 1, "car": 1}
    assert q["short_tracks"] == 1
    assert q["fragmentation_events"] == 1
    assert q["fragmented_tracks"] == 1
    assert q["lost_tracks"] == 1
    assert q["duplicate_ids"] == 2
    assert q["id_switches"] is None


def test_compute_track_quality_empty() -> None:
    df = pd.DataFrame(columns=["frame", "track_id", "class"])
    q = compute_track_quality(df)
    assert q["total_tracks"] == 0
    assert q["duplicate_ids"] == 0


def test_bytetrack_produces_stable_ids_on_simple_sequence() -> None:
    pytest.importorskip("ultralytics")
    pytest.importorskip("lap")
    tracker = create_tracker("bytetrack", frame_rate=30)
    frame = np.zeros((360, 640, 3), dtype=np.uint8)

    observed_ids = []
    for i in range(10):
        x1 = 100.0 + i * 8.0
        xyxy = np.array([[x1, 120.0, x1 + 50.0, 260.0]], dtype=np.float32)
        conf = np.array([0.92], dtype=np.float32)
        cls = np.array([0.0], dtype=np.float32)
        tracks = tracker.update(xyxy, conf, cls, frame)
        if len(tracks):
            observed_ids.append(int(tracks[0][4]))

    assert len(observed_ids) >= 8
    assert len(set(observed_ids)) == 1
