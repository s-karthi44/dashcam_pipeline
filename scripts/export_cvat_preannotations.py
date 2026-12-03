"""Export tracks.csv (+ optional interactions/metadata) to CVAT Video 1.1 XML and draft window_labels.csv.

Saves 80-90% of manual CVAT annotation effort by pre-populating tracked person/vehicle
bounding boxes, track IDs, person-vehicle associations, and draft temporal window labels
compatible with scripts/extract_features.py --labels.
"""

from __future__ import annotations

import argparse
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any
from xml.dom import minidom

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import pandas as pd

from src.behaviour import compute_window_primitives, extract_evidence_tags, merge_track_features
from src.interaction import extract_person_vehicle_interactions
from src.trajectory import extract_trajectory_features
from src.utils.io import ensure_dir

CVAT_LABELS = ("person", "car", "motorcycle", "bicycle", "bus", "truck")


def _infer_video_meta(
    tracks_df: pd.DataFrame,
    video_path: str | Path | None = None,
    summary_path: str | Path | None = None,
) -> tuple[int, int, int, float]:
    """Resolve (width, height, total_frames, fps) from video, summary.json, or tracks bounds."""
    if summary_path and Path(summary_path).exists():
        summary = json.loads(Path(summary_path).read_text(encoding="utf-8"))
        res = summary.get("resolution") or [1920, 1080]
        total = summary.get("source_frame_count") or (
            int(tracks_df["frame"].max()) + 1 if not tracks_df.empty else 1
        )
        fps = float(summary.get("source_fps") or 20.0)
        return int(res[0]), int(res[1]), int(total), fps

    if video_path and Path(video_path).exists():
        cap = cv2.VideoCapture(str(video_path))
        if cap.isOpened():
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or (
                int(tracks_df["frame"].max()) + 1 if not tracks_df.empty else 1
            )
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 20.0)
            cap.release()
            return w, h, total, fps

    max_x = int(tracks_df["x2"].max()) + 1 if not tracks_df.empty else 1920
    max_y = int(tracks_df["y2"].max()) + 1 if not tracks_df.empty else 1080
    total = int(tracks_df["frame"].max()) + 1 if not tracks_df.empty else 1
    return max(max_x, 640), max(max_y, 480), total, 20.0


def _lookup_clip_category(
    metadata_csv: str | Path | None,
    video_name: str | None,
) -> str | None:
    """Look up behaviour_category from annotations_metadata_template.csv if provided."""
    if not metadata_csv or not video_name or not Path(metadata_csv).exists():
        return None
    meta = pd.read_csv(metadata_csv)
    if "video_filename" not in meta.columns or "behaviour_category" not in meta.columns:
        return None
    match = meta[meta["video_filename"].astype(str) == str(video_name)]
    if match.empty:
        return None
    return str(match["behaviour_category"].iloc[0]).strip()


def build_draft_window_labels(
    tracks_df: pd.DataFrame,
    fps: float = 20.0,
    min_track_frames: int = 5,
    clip_category: str | None = None,
) -> pd.DataFrame:
    """Create draft window_labels.csv rows for each eligible person track."""
    cols = [
        "track_id",
        "start_frame",
        "end_frame",
        "label",
        "primitives",
        "nearest_vehicle_id",
        "annotator_id",
        "notes",
    ]
    if tracks_df.empty:
        return pd.DataFrame(columns=cols)

    traj_df = extract_trajectory_features(tracks_df, fps=fps)
    inter_df = extract_person_vehicle_interactions(tracks_df, fps=fps)
    merged = merge_track_features(traj_df, inter_df)
    if merged.empty:
        return pd.DataFrame(columns=cols)

    rows: list[dict[str, Any]] = []
    for tid, grp in merged.groupby("track_id", sort=True):
        g = grp.sort_values("frame").reset_index(drop=True)
        if len(g) < min_track_frames:
            continue

        start_f = int(g["frame"].iloc[0])
        end_f = int(g["frame"].iloc[-1])

        prim_dict = compute_window_primitives(g)
        tags = extract_evidence_tags(prim_dict)
        prim_str = ";".join(tags) if tags else ""

        valid_vehs = g.loc[g["nearest_vehicle_id"] >= 0, "nearest_vehicle_id"]
        nearest_vid = int(valid_vehs.mode().iloc[0]) if not valid_vehs.empty else -1

        if clip_category in ("normal", "continuous_normal"):
            draft_label = "normal"
        elif clip_category == "hard_negative":
            draft_label = "hard_negative"
        elif clip_category == "suspicious_associated":
            # Only tag tracks showing vehicle proximity/interaction cues; others likely passersby
            has_cue = bool(tags) or bool((g["is_near_vehicle"] > 0).any())
            draft_label = "suspicious_associated" if has_cue else "normal"
        else:
            draft_label = "VERIFY_LABEL"

        rows.append(
            {
                "track_id": int(tid),
                "start_frame": start_f,
                "end_frame": end_f,
                "label": draft_label,
                "primitives": prim_str,
                "nearest_vehicle_id": nearest_vid,
                "annotator_id": "auto_preannotation",
                "notes": f"auto_draft ({len(g)} tracked frames); verify in CVAT",
            }
        )

    return pd.DataFrame(rows, columns=cols)


def build_cvat_video_xml(
    tracks_df: pd.DataFrame,
    draft_labels_df: pd.DataFrame,
    task_name: str,
    width: int,
    height: int,
    total_frames: int,
    min_track_frames: int = 2,
    max_interp_gap: int = 3,
) -> str:
    """Build CVAT for Video 1.1 XML string from tracked boxes and draft attributes."""
    root = ET.Element("annotations")
    ET.SubElement(root, "version").text = "1.1"

    meta = ET.SubElement(root, "meta")
    task = ET.SubElement(meta, "task")
    ET.SubElement(task, "name").text = task_name
    ET.SubElement(task, "size").text = str(total_frames)
    ET.SubElement(task, "mode").text = "interpolation"
    orig_size = ET.SubElement(task, "original_size")
    ET.SubElement(orig_size, "width").text = str(width)
    ET.SubElement(orig_size, "height").text = str(height)

    labels_el = ET.SubElement(task, "labels")
    present_classes = (
        sorted(tracks_df["class"].astype(str).unique().tolist()) if not tracks_df.empty else []
    )
    all_labels = list(dict.fromkeys(list(CVAT_LABELS) + present_classes))
    for lbl in all_labels:
        lbl_el = ET.SubElement(labels_el, "label")
        ET.SubElement(lbl_el, "name").text = lbl
        ET.SubElement(lbl_el, "type").text = "rectangle"
        if lbl == "person":
            attrs = ET.SubElement(lbl_el, "attributes")
            for attr_name, input_type, default_val, values in [
                ("behaviour_label", "select", "normal", "normal\nsuspicious_associated\nhard_negative"),
                ("primitives", "text", "", ""),
                ("interacting_vehicle_id", "text", "-1", ""),
            ]:
                a_el = ET.SubElement(attrs, "attribute")
                ET.SubElement(a_el, "name").text = attr_name
                ET.SubElement(a_el, "mutable").text = "False"
                ET.SubElement(a_el, "input_type").text = input_type
                ET.SubElement(a_el, "default_value").text = default_val
                ET.SubElement(a_el, "values").text = values

    draft_by_tid: dict[int, dict[str, Any]] = {}
    if not draft_labels_df.empty:
        for rec in draft_labels_df.to_dict("records"):
            draft_by_tid[int(rec["track_id"])] = rec

    if not tracks_df.empty:
        for tid, grp in tracks_df.groupby("track_id", sort=True):
            g = grp.sort_values("frame").drop_duplicates(subset=["frame"], keep="first").reset_index(drop=True)
            if len(g) < min_track_frames:
                continue

            # Assign a single consistent label per CVAT track (majority class)
            maj_class = str(g["class"].mode().iloc[0])
            trk_el = ET.SubElement(
                root,
                "track",
                id=str(int(tid)),
                label=maj_class,
                source="auto",
            )

            draft = draft_by_tid.get(int(tid))
            prev_row: dict[str, Any] | None = None
            for rec in g.to_dict("records"):
                f_idx = int(rec["frame"])
                if prev_row is not None and (f_idx - int(prev_row["frame"])) > (max_interp_gap + 1):
                    # Close out visibility during long gaps so CVAT does not interpolate across occlusions
                    ET.SubElement(
                        trk_el,
                        "box",
                        frame=str(int(prev_row["frame"]) + 1),
                        outside="1",
                        occluded="0",
                        keyframe="1",
                        xtl=f"{float(prev_row['x1']):.2f}",
                        ytl=f"{float(prev_row['y1']):.2f}",
                        xbr=f"{float(prev_row['x2']):.2f}",
                        ybr=f"{float(prev_row['y2']):.2f}",
                        z_order="0",
                    )

                box_el = ET.SubElement(
                    trk_el,
                    "box",
                    frame=str(f_idx),
                    outside="0",
                    occluded="0",
                    keyframe="1",
                    xtl=f"{float(rec['x1']):.2f}",
                    ytl=f"{float(rec['y1']):.2f}",
                    xbr=f"{float(rec['x2']):.2f}",
                    ybr=f"{float(rec['y2']):.2f}",
                    z_order="0",
                )
                if maj_class == "person" and draft is not None and prev_row is None:
                    lbl_val = draft["label"] if draft["label"] != "VERIFY_LABEL" else "normal"
                    a1 = ET.SubElement(box_el, "attribute", name="behaviour_label")
                    a1.text = str(lbl_val)
                    a2 = ET.SubElement(box_el, "attribute", name="primitives")
                    a2.text = str(draft["primitives"])
                    a3 = ET.SubElement(box_el, "attribute", name="interacting_vehicle_id")
                    a3.text = str(draft["nearest_vehicle_id"])

                prev_row = rec

            if prev_row is not None:
                end_f = int(prev_row["frame"]) + 1
                if end_f < total_frames:
                    ET.SubElement(
                        trk_el,
                        "box",
                        frame=str(end_f),
                        outside="1",
                        occluded="0",
                        keyframe="1",
                        xtl=f"{float(prev_row['x1']):.2f}",
                        ytl=f"{float(prev_row['y1']):.2f}",
                        xbr=f"{float(prev_row['x2']):.2f}",
                        ybr=f"{float(prev_row['y2']):.2f}",
                        z_order="0",
                    )

    rough = ET.tostring(root, encoding="utf-8")
    pretty = minidom.parseString(rough).toprettyxml(indent="  ", encoding="utf-8")
    return pretty.decode("utf-8")


def export_cvat_preannotations(
    tracks_csv: str | Path,
    out_dir: str | Path | None = None,
    video_path: str | Path | None = None,
    summary_path: str | Path | None = None,
    metadata_csv: str | Path | None = None,
    clip_category: str | None = None,
    min_track_frames: int = 2,
    min_label_frames: int = 5,
    max_interp_gap: int = 3,
) -> tuple[Path, Path]:
    """Export CVAT Video 1.1 XML and draft window_labels.csv from tracks.csv."""
    tracks_p = Path(tracks_csv)
    target_dir = ensure_dir(out_dir if out_dir else tracks_p.parent)
    tracks_df = pd.read_csv(tracks_p)

    inferred_summary = summary_path or (tracks_p.parent / "summary.json")
    w, h, total_frames, fps = _infer_video_meta(
        tracks_df,
        video_path=video_path,
        summary_path=inferred_summary,
    )

    video_name = Path(video_path).name if video_path else tracks_p.parent.name
    resolved_category = clip_category or _lookup_clip_category(metadata_csv, video_name)

    draft_df = build_draft_window_labels(
        tracks_df,
        fps=fps,
        min_track_frames=min_label_frames,
        clip_category=resolved_category,
    )
    xml_str = build_cvat_video_xml(
        tracks_df=tracks_df,
        draft_labels_df=draft_df,
        task_name=Path(video_name).stem,
        width=w,
        height=h,
        total_frames=total_frames,
        min_track_frames=min_track_frames,
        max_interp_gap=max_interp_gap,
    )

    xml_path = target_dir / "cvat_preannotations.xml"
    labels_path = target_dir / "window_labels_draft.csv"
    xml_path.write_text(xml_str, encoding="utf-8")
    draft_df.to_csv(labels_path, index=False)
    return xml_path, labels_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Export tracks.csv to CVAT Video 1.1 XML + draft window_labels.csv")
    parser.add_argument("--tracks", required=True, help="Path to tracks.csv")
    parser.add_argument("--video", default=None, help="Optional source video path for width/height/fps")
    parser.add_argument("--summary", default=None, help="Optional summary.json path")
    parser.add_argument("--metadata-csv", default=None, help="Optional recording metadata CSV for category lookup")
    parser.add_argument(
        "--clip-category",
        default=None,
        choices=["normal", "suspicious_associated", "hard_negative", "continuous_normal"],
        help="Optional known staged clip category to pre-fill draft window labels",
    )
    parser.add_argument("--out-dir", default=None, help="Output directory (defaults to tracks.csv parent)")
    parser.add_argument("--min-track-frames", type=int, default=2)
    parser.add_argument("--min-label-frames", type=int, default=5)
    parser.add_argument("--max-interp-gap", type=int, default=3)
    args = parser.parse_args()

    xml_path, labels_path = export_cvat_preannotations(
        tracks_csv=args.tracks,
        out_dir=args.out_dir,
        video_path=args.video,
        summary_path=args.summary,
        metadata_csv=args.metadata_csv,
        clip_category=args.clip_category,
        min_track_frames=args.min_track_frames,
        min_label_frames=args.min_label_frames,
        max_interp_gap=args.max_interp_gap,
    )
    print(f"Saved CVAT XML to {xml_path}")
    print(f"Saved draft window labels to {labels_path}")


if __name__ == "__main__":
    main()
