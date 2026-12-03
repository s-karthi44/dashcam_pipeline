"""Unit tests for triage.csv filtering and batch runner behavior."""

from pathlib import Path

import pandas as pd

from scripts.batch_process_triage import filter_triage_rows


def test_filter_triage_rows_on_real_triage_or_sample() -> None:
    df = pd.DataFrame(
        [
            {"file": "a.mp4", "readable": True, "camera": "static", "frames_with_person": 12, "tag": "REVIEW_person_near_vehicle"},
            {"file": "b.mp4", "readable": True, "camera": "static", "frames_with_person": 0, "tag": "no_person"},
            {"file": "c.mp4", "readable": True, "camera": "moving", "frames_with_person": 8, "tag": "person_present"},
            {"file": "d.mp4", "readable": False, "camera": "static", "frames_with_person": 5, "tag": "corrupt"},
        ]
    )
    out = filter_triage_rows(df, camera="static", tags=["REVIEW_person_near_vehicle", "person_present"])
    assert len(out) == 1
    assert out.loc[0, "file"] == "a.mp4"

    real_triage = Path("data/interim/drive_triage/triage.csv")
    if real_triage.exists():
        real_df = pd.read_csv(real_triage)
        review = filter_triage_rows(real_df, camera="static", tags=["REVIEW_person_near_vehicle"])
        assert len(review) == 10
