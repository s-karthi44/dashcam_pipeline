"""Streamlit Demo UI for Dashcam Suspicious Behaviour Risk Analysis (PRD Section 22 & 33).

Run locally:
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.enhancement import ENHANCER_MODES
from src.pipeline import run as run_video_pipeline
from src.risk import RISK_NOTICE, evaluate_run_risk
from src.tracking import TRACKER_TYPES
from src.utils.io import ensure_dir, load_config


def _list_raw_videos() -> list[Path]:
    raw_dir = REPO_ROOT / "data" / "raw"
    if not raw_dir.exists():
        return []
    exts = {".mp4", ".avi", ".mov", ".mkv"}
    return sorted([p for p in raw_dir.iterdir() if p.suffix.lower() in exts])


def _list_behaviour_models() -> list[Path]:
    beh_dir = REPO_ROOT / "models" / "behaviour"
    if not beh_dir.exists():
        return []
    return sorted(beh_dir.rglob("*.joblib"))


def _read_frame_rgb(video_path: Path, frame_idx: int):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        return None
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def main() -> None:
    st.set_page_config(page_title="Dashcam Suspicious Behaviour Risk Analysis", layout="wide")
    cfg = load_config()

    st.title("Dashcam Suspicious Behaviour Risk Analysis")
    st.info(
        f"**Research Prototype Notice:** {RISK_NOTICE}. "
        "This system models observable movement and proximity patterns by track ID only "
        "(no face recognition or identity tracking)."
    )

    with st.sidebar:
        st.header("1. Video Input")
        uploaded = st.file_uploader("Upload dashcam video", type=["mp4", "avi", "mov", "mkv"])
        raw_videos = _list_raw_videos()
        selected_raw = st.selectbox(
            "Or select from data/raw/",
            options=[None] + raw_videos,
            format_func=lambda p: "-- Select existing clip --" if p is None else p.name,
        )

        st.header("2. Pipeline Configuration")
        scenario = st.selectbox("Scenario", options=["s1", "s2"], index=0)
        enhance_mode = st.selectbox(
            "Enhancement Mode",
            options=list(ENHANCER_MODES),
            index=list(ENHANCER_MODES).index(cfg.get("enhancement", {}).get("mode", "classical_fast")),
        )
        tracker_type = st.selectbox("Tracker", options=list(TRACKER_TYPES), index=0)
        conf_thresh = st.slider("Detection Confidence", min_value=0.10, max_value=0.80, value=0.25, step=0.05)
        stride = st.slider("Frame Stride", min_value=1, max_value=5, value=1)
        max_frames = st.number_input("Max Frames (0 = full video)", min_value=0, value=120, step=30)
        device = st.selectbox("Device", options=["cpu", "0"], index=0)

        st.header("3. Pose, Model & Hysteresis")
        pose_enabled = st.checkbox("Enable YOLO-Pose (with gating & fallback)", value=False)
        beh_models = _list_behaviour_models()
        model_choice = st.selectbox(
            "Behaviour Model",
            options=[None] + beh_models,
            format_func=lambda p: "Observable Primitive Heuristic Preview (Untrained)" if p is None else p.name,
        )
        alert_thresh = st.slider("Alert Threshold", min_value=30, max_value=90, value=60)
        clear_thresh = st.slider("Clear Threshold", min_value=10, max_value=int(alert_thresh), value=min(40, int(alert_thresh)))
        consec_high = st.slider("Consecutive High Windows (N)", min_value=1, max_value=10, value=3)
        consec_low = st.slider("Consecutive Low Windows (M)", min_value=1, max_value=10, value=5)

        run_btn = st.button("Run Analysis", type="primary", use_container_width=True)

    video_path: Path | None = None
    if uploaded is not None:
        up_dir = ensure_dir(REPO_ROOT / "data" / "interim" / "streamlit_uploads")
        video_path = up_dir / uploaded.name
        video_path.write_bytes(uploaded.getvalue())
    elif selected_raw is not None:
        video_path = selected_raw

    if run_btn:
        if video_path is None or not video_path.exists():
            st.error("Please upload a video or choose one from data/raw/.")
            return

        out_dir = REPO_ROOT / "data" / "interim" / f"ui_{video_path.stem}_{enhance_mode}_{scenario}"
        with st.status("Running dashcam analysis pipeline...", expanded=True) as status:
            st.write("Stage 1: Frame enhancement, YOLOv8n detection & tracking...")
            summary = run_video_pipeline(
                video=video_path,
                out=out_dir,
                enhance=enhance_mode,
                weights=cfg.get("detection", {}).get("weights", "models/detector/yolov8n.pt"),
                conf=float(conf_thresh),
                imgsz=int(cfg.get("detection", {}).get("image_size", 960)),
                stride=int(stride),
                max_frames=None if int(max_frames) == 0 else int(max_frames),
                save_video=True,
                device=device,
                tracker_type=tracker_type,
                scenario=scenario,
            )

            st.write("Stage 2: Trajectory, interaction, optional ego-motion/pose, risk & hysteresis...")
            effective_fps = float(summary.get("source_fps", 20.0)) / max(1, int(stride))
            risk_res = evaluate_run_risk(
                video=video_path,
                run_dir=out_dir,
                fps=effective_fps,
                scenario=scenario,
                enhance_mode=enhance_mode,
                pose_enabled=pose_enabled,
                pose_weights=cfg.get("pose", {}).get("weights", "models/pose/yolov8n-pose.pt"),
                device=device,
                window_size=int(cfg.get("behaviour", {}).get("window_size", 30)),
                window_stride=int(cfg.get("behaviour", {}).get("window_stride", 10)),
                min_window_frames=int(cfg.get("behaviour", {}).get("min_window_frames", 10)),
                model_path=model_choice,
                alert_threshold=float(alert_thresh),
                clear_threshold=float(clear_thresh),
                consecutive_high=int(consec_high),
                consecutive_low=int(consec_low),
            )
            status.update(label="Analysis complete", state="complete")

        st.session_state["last_run"] = {
            "out_dir": str(out_dir),
            "summary": summary,
            "risk_res": risk_res,
        }

    state = st.session_state.get("last_run")
    if not state:
        st.caption("Select a video and click **Run Analysis** to inspect detections, tracks, risk scores, and alerts.")
        return

    out_dir = Path(state["out_dir"])
    summary = state["summary"]
    risk_res = state["risk_res"]
    scored_df: pd.DataFrame = risk_res["scored_windows"]
    alerts: list[dict] = risk_res["alerts"]

    # Top KPI row
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Pipeline FPS", summary.get("pipeline_fps", 0.0))
    c2.metric("Frames Processed", summary.get("frames_processed", 0))
    c3.metric("Unique Tracks", summary.get("track_quality", {}).get("total_tracks", 0))
    c4.metric("Alerts Triggered", len(alerts))

    tab_vid, tab_risk, tab_alerts, tab_metrics = st.tabs(
        ["Annotated Video & Tracks", "Risk Score & Evidence", "Alerts & Clips", "Metrics & Summary"]
    )

    with tab_vid:
        ann_path = out_dir / "annotated.mp4"
        col_a, col_b = st.columns([2, 1])
        with col_a:
            if ann_path.exists():
                st.video(str(ann_path))
                n_frames = max(1, int(summary.get("frames_processed", 1)))
                if n_frames > 1:
                    f_idx = st.slider("Inspect Annotated Frame", 0, n_frames - 1, 0)
                    rgb = _read_frame_rgb(ann_path, f_idx)
                    if rgb is not None:
                        st.image(rgb, caption=f"Annotated Frame #{f_idx}", use_column_width=True)
        with col_b:
            st.subheader("Tracked IDs")
            tracks_df = pd.read_csv(out_dir / "tracks.csv")
            if not tracks_df.empty:
                grp = (
                    tracks_df.groupby(["track_id", "class"], as_index=False)
                    .agg(first_frame=("frame", "min"), last_frame=("frame", "max"), frames=("frame", "count"))
                    .sort_values("track_id")
                )
                st.dataframe(grp, use_container_width=True, hide_index=True)

    with tab_risk:
        st.caption(f"Scoring source: `{risk_res['score_source']}` — {RISK_NOTICE}")
        if scored_df.empty:
            st.warning("Not enough tracked frames to form temporal windows.")
        else:
            st.line_chart(
                scored_df.pivot_table(index="window_start", columns="track_id", values="risk_score", aggfunc="max")
            )
            display_cols = [
                c
                for c in [
                    "track_id",
                    "window_start",
                    "window_end",
                    "risk_score",
                    "risk_level",
                    "hysteresis_event",
                    "evidence",
                ]
                if c in scored_df.columns
            ]
            st.dataframe(scored_df[display_cols], use_container_width=True, hide_index=True)

    with tab_alerts:
        if not alerts:
            st.success("No hysteresis-confirmed suspicious behaviour alerts triggered in this run.")
        else:
            for idx, al in enumerate(alerts, start=1):
                with st.expander(
                    f"Alert #{idx} — Person Track #{al['person_id']} | Score {al['risk_score']} ({al['level']})",
                    expanded=True,
                ):
                    st.write(f"**Notice:** {al['notice']}")
                    st.write(f"**Evidence:** {', '.join(al['evidence']) or 'Model probability threshold exceeded'}")
                    st.json(al)
                    if al.get("video_clip") and Path(al["video_clip"]).exists():
                        st.video(al["video_clip"])

    with tab_metrics:
        st.subheader("Pipeline Latency & Track Quality")
        st.json(summary)
        pose_df = risk_res.get("pose_df")
        if isinstance(pose_df, pd.DataFrame) and not pose_df.empty:
            st.metric("Usable Pose Rate", f"{pose_df['pose_usable'].mean():.1%}")
        if risk_res.get("ego_ablation"):
            st.subheader("S2 Ego-Motion OFF vs ON")
            st.json(risk_res["ego_ablation"])


if __name__ == "__main__":
    main()
