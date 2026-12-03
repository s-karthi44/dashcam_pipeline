# Dashcam Suspicious Behaviour Risk Analysis System

Modular low-light dashcam pipeline for detection, tracking, trajectory/interaction analysis, pose estimation, S2 ego-motion compensation, and calibrated suspicious behaviour risk scoring (human review required).

## Current Status (Phases 1–9 Implemented)
- **Scenarios:** **S1** (parked/static camera) and **S2** (moving dashcam with Lucas-Kanade + RANSAC ego-motion compensation).
- **Enhancement (`src/enhancement/`):** `none`, `classical_fast`, `classical`, `hatre` (Highlight-Aware Temporal Retinex), plus optional pluggable `learned` wrapper (falls back cleanly if checkpoint is unavailable).
- **Detection (`src/detection/yolo.py`):** Ultralytics YOLOv8n (`person`, `bicycle`, `car`, `motorcycle`, `bus`, `truck`).
- **Tracking (`src/tracking/`):** `ByteTrack` (primary) and `BoT-SORT` (comparison), with per-run track quality diagnostics (`duplicate_ids`, `short_tracks`, `fragmentation_events`, `lost_tracks`).
- **Ego-Motion Compensation (`src/ego_motion/compensation.py`):** Background-masked Lucas-Kanade optical flow + RANSAC affine estimation + `ego-motion OFF vs ON` ablation for S2 moving dashcams.
- **Trajectory Features (`src/trajectory/features.py`):** Computes `center_x`, `center_y`, `dx`, `dy`, `displacement`, `speed`, `acceleration`, `direction`, `direction_change`, `stop_duration`, `movement_duration`, `dwell_time`, and `approach_retreat_trend` into `trajectories.csv`.
- **Person–Vehicle Interaction (`src/interaction/person_vehicle.py`):** Computes `person_vehicle_distance`, `nearest_vehicle_id`, `distance_change`, `approach_speed`, `retreat_speed`, `dwell_time_near_vehicle`, `time_spent_around_vehicle`, and `repeated_approach_count`/`repeated_retreat_count` into `interactions.csv` (strictly using `track_id`, never identity).
- **Pose & Kinematic Fallback (`src/pose/yolo_pose.py`):** Ultralytics YOLO-Pose (`models/pose/yolov8n-pose.pt`) with box-size and keypoint-confidence gating (`pose_usable`), wrist kinematics, arm extension, hand-to-vehicle distance, torso orientation, and clean fallback to trajectory + interaction features.
- **Behaviour Models & Temporal Windows (`src/behaviour/`, `scripts/`):** Generates 30/60-frame sliding windows into `features.parquet`, observable behaviour primitive flags (`prim_*`), `(N, C, T)` sequence tensors, leakage-safe session/actor/location splitting, **Random Forest**, **XGBoost**, **LightGBM**, **XceptionTime**, and Cohen's kappa evaluation.
- **Calibration, Risk Score, Hysteresis & Alerts (`src/risk/`, `src/alerts/`):** Platt scaling & Isotonic calibration, bounded `0–100` risk score with observable evidence tags, `N`-high / `M`-low hysteresis, and `alerts.jsonl` + short evidence video clip export (`human_review_required: true`).
- **Streamlit Demo UI (`app/streamlit_app.py`):** Interactive video upload/selection, enhancement/tracker/confidence controls, annotated playback, risk timeline, evidence, alert clips, and latency/track metrics.
- **Configuration (`configs/`):** YAML-driven defaults (`default.yaml`, `s1.yaml`, `s2.yaml`) with CLI overrides.

## Setup
```bash
pip install -r requirements.txt
```

## Run Pipeline
```bash
# GPU (local GTX 1650 or Colab T4)
python -m src.pipeline --video data/raw/YOUR.mp4 --out data/interim/run1 --device 0

# CPU or custom config / enhancement mode
python -m src.pipeline --video data/raw/YOUR.mp4 --out data/interim/run1 --config configs/s1.yaml --enhance classical_fast --stride 1 --device cpu

# Enhancement comparison (raw vs classical_fast vs classical vs hatre)
python -m src.compare_enhance --video data/raw/YOUR.mp4 --max-frames 300 --device 0

# Trajectory and person-vehicle interaction extraction from tracks.csv
python -m src.trajectory.features --tracks data/interim/run1/tracks.csv --fps 30
python -m src.interaction.person_vehicle --tracks data/interim/run1/tracks.csv --fps 30

# Export CVAT Video 1.1 pre-annotations + draft window labels
python scripts/export_cvat_preannotations.py --tracks data/interim/run1/tracks.csv --video data/raw/YOUR.mp4

# Extract pose + temporal window features into features.parquet
python scripts/extract_features.py --tracks data/interim/run1/tracks.csv --video data/raw/YOUR.mp4 --fps 30 --window-size 30 --window-stride 10

# Train & evaluate baselines (after CVAT labels are added)
python scripts/train_baselines.py --features data/processed/features.parquet --out models/behaviour/baselines
python scripts/train_xceptiontime.py --tracks data/interim/run1/trajectories.csv --windows data/processed/features.parquet --out models/behaviour/xceptiontime
python scripts/evaluate.py --model models/behaviour/baselines/random_forest_full.joblib --features data/processed/features.parquet

# S2 Ego-motion compensation + OFF vs ON ablation (for moving dashcams)
python -m src.ego_motion.compensation --video data/raw/YOUR_S2.mp4 --tracks data/interim/run_s2/tracks.csv --fps 20 --ablation

# Launch Streamlit Demo UI
streamlit run app/streamlit_app.py
```

## Outputs (`data/interim/<run>/`)
- `detections.csv` — `frame,class,confidence,x1,y1,x2,y2,blur_score`
- `tracks.csv` — `frame,track_id,class,confidence,x1,y1,x2,y2,blur_score`
- `ego_motion.csv` / `tracks_compensated.csv` — S2 camera transform estimates and stabilized track coordinates
- `trajectories.csv` — per-track kinematics (`center_x`, `center_y`, `dx`, `dy`, `speed`, `acceleration`, `direction`, `direction_change`, `dwell_time`, etc.)
- `interactions.csv` — person-to-nearest-vehicle distance, approach/retreat speeds, dwell time, and repeated approach/retreat counts
- `pose_features.csv` — gated pose kinematics (`pose_usable`, `pose_confidence`, wrist velocity, arm extension, hand-to-vehicle distance, body bend)
- `features.parquet` / `features_scored.parquet` — sliding-window flat features (`traj_*`, `inter_*`, `pose_*`, `qual_*`, `prim_*`) and calibrated `0–100` risk scores
- `alerts.jsonl` / `clips/` — hysteresis-triggered alert records and saved evidence clips
- `annotated.mp4` — bounding boxes + persistent track IDs
- `summary.json` — FPS, per-stage latency, unique track IDs per class, and track quality diagnostics

## Tests
```bash
pytest
```

## Roadmap & User Checklist
See [PROJECT_ROADMAP_AND_USER_CHECKLIST.md](PROJECT_ROADMAP_AND_USER_CHECKLIST.md) and [PRD_Antigravity_Dashcam_Suspicious_Behaviour.md](PRD_Antigravity_Dashcam_Suspicious_Behaviour.md).
