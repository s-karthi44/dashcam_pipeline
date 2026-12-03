"""Unit tests for CVAT 1.1 XML pre-annotation and draft window_labels export."""

import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

from scripts.export_cvat_preannotations import export_cvat_preannotations


def test_export_cvat_preannotations_xml_and_draft_labels(tmp_path: Path) -> None:
    rows = []
    # Car track #2 across frames 0..19
    for f in range(20):
        rows.append(
            {
                "frame": f,
                "track_id": 2,
                "class": "car",
                "confidence": 0.92,
                "x1": 300.0,
                "y1": 100.0,
                "x2": 450.0,
                "y2": 220.0,
                "blur_score": 80.0,
            }
        )
    # Person track #1 across frames 0..5 and 12..18 (gap > max_interp_gap=3)
    for f in list(range(6)) + list(range(12, 19)):
        rows.append(
            {
                "frame": f,
                "track_id": 1,
                "class": "person",
                "confidence": 0.88,
                "x1": 220.0 + f * 4.0,
                "y1": 110.0,
                "x2": 260.0 + f * 4.0,
                "y2": 220.0,
                "blur_score": 80.0,
            }
        )

    tracks_path = tmp_path / "tracks.csv"
    pd.DataFrame(rows).to_csv(tracks_path, index=False)

    summary_path = tmp_path / "summary.json"
    summary_path.write_text(
        '{"resolution": [1280, 720], "source_frame_count": 30, "source_fps": 20.0}',
        encoding="utf-8",
    )

    xml_path, labels_path = export_cvat_preannotations(
        tracks_csv=tracks_path,
        out_dir=tmp_path / "cvat_out",
        summary_path=summary_path,
        clip_category="suspicious_associated",
        max_interp_gap=3,
    )

    assert xml_path.exists()
    assert labels_path.exists()

    root = ET.fromstring(xml_path.read_text(encoding="utf-8"))
    assert root.findtext("version") == "1.1"
    assert root.findtext("./meta/task/size") == "30"
    tracks = root.findall("track")
    assert len(tracks) == 2

    person_track = [t for t in tracks if t.attrib["label"] == "person"][0]
    outside_boxes = [b for b in person_track.findall("box") if b.attrib.get("outside") == "1"]
    # Closed at frame 6 (gap) and frame 19 (end before size=30)
    assert [b.attrib["frame"] for b in outside_boxes] == ["6", "19"]

    draft = pd.read_csv(labels_path)
    assert list(draft.columns) == [
        "track_id",
        "start_frame",
        "end_frame",
        "label",
        "primitives",
        "nearest_vehicle_id",
        "annotator_id",
        "notes",
    ]
    assert len(draft) == 1
    assert int(draft.loc[0, "track_id"]) == 1
    assert int(draft.loc[0, "nearest_vehicle_id"]) == 2
    assert draft.loc[0, "label"] == "suspicious_associated"
