# Dashcam Suspicious Behaviour Risk Analysis — Project Roadmap & User Checklist

This document translates [PRD_Antigravity_Dashcam_Suspicious_Behaviour.md](PRD_Antigravity_Dashcam_Suspicious_Behaviour.md) into a concrete execution plan based on your confirmed setup:

- **Workspace:** `d:\dashcam_pipeline`
- **Local Machine:** Python 3.12.10, **NVIDIA GeForce GTX 1650 (4 GB VRAM)**
- **Colab GPU:** Used for heavy training (`XceptionTime`, optional `NeuroLux-v2`) and GPU-heavy ablations
- **Code Sync:** GitHub (code/configs/tests) + Google Drive (videos/datasets/checkpoints/outputs)
- **Scope Order:** Build & stabilize **S1 (parked/static camera)** completely before starting **S2 (moving/creeping dashcam)**

---

## Part 1: What We Are Going to Build (Step-by-Step Roadmap)

Every stage follows the PRD Definition of Done: **Implementation + Unit Test + Small Real-Data Validation + Saved Output + Metrics/Log + README Update**.

### Phase 1 — Repository Refactor, Configs & Baseline Tests *(Starting Now)*
**Goal:** Convert the Phase 1–3 prototype into the modular PRD architecture without breaking working code.
- Reorganize `src/` into clean modules while keeping `python -m src.pipeline` working:
  - `src/enhancement/` (`classical.py` preserving `none`, `classical_fast`, `classical`; `learned.py` as an optional pluggable wrapper that fails gracefully if no checkpoint is provided)
  - `src/detection/yolo.py` (YOLOv8n wrapper for `person`, `bicycle`, `car`, `motorcycle`, `bus`, `truck`)
  - `src/tracking/byte_track.py` (and `bot_sort.py` later) + track quality diagnostics (ID switches, lost tracks, fragmentation, short tracks, duplicate IDs)
  - `src/utils/` (`io.py`, `metrics.py`, `logging.py`)
- Add YAML configuration files (`configs/default.yaml`, `configs/s1.yaml`, `configs/s2.yaml`) so no paths, thresholds, or model locations are hardcoded.
- Add `.gitignore` (to exclude videos, `.pt` checkpoints, `.parquet` datasets, and run outputs from Git) and `pyproject.toml`.
- Add unit tests in `tests/` (`test_enhancement.py`, `test_detection.py`, `test_tracking.py`) and smoke-test on `data/raw/test_night.mp4`.

### Phase 2 — Real S1 Video Validation *(Requires Your First Real Clip)*
**Goal:** Validate `video → enhancement → YOLOv8n → ByteTrack` on real parked-dashcam footage before building downstream features.
- Run the pipeline locally on your GTX 1650 (`--device 0`) on a real short night/low-light clip.
- Inspect `detections.csv`, `tracks.csv`, `annotated.mp4`, and `summary.json`.
- Run enhancement comparison (`none` vs `classical_fast` vs `classical`) and verify track ID stability by eye.

### Phase 3 — Trajectory & Person–Vehicle Interaction Features *(S1)*
**Goal:** Turn raw `tracks.csv` boxes into structured movement and vehicle-proximity signals.
- **`src/trajectory/features.py` → `trajectories.csv`:**
  - `center_x`, `center_y`, `dx`, `dy`, displacement, speed, acceleration, direction, direction change, stop duration, movement duration, `dwell_time`, approach/retreat trend.
- **`src/interaction/person_vehicle.py`:**
  - Person-to-vehicle distance, nearest vehicle track ID, distance change, approach speed, retreat speed, dwell time near vehicle, repeated approach/retreat counts, time spent around vehicle, interaction start/end frames.
  - Strictly associated with **track IDs**, never identity or face recognition.
- Unit tests (`test_trajectory.py`, interaction checks) verifying no unexpected NaNs and non-negative distances.

### Phase 4 — YOLO-Pose & Kinematic Fallback
**Goal:** Add upper-body/hand kinematics when video quality allows, without breaking on small/blurry/night detections.
- **`src/pose/yolo_pose.py`:**
  - Run Ultralytics YOLO-Pose on tracked persons and associate keypoints with `track_id`.
  - **Gating & Fallback:** If bounding box height `< min_box_height` (e.g., 80 px), mean keypoint confidence `< min_keypoint_confidence` (e.g., 0.40), or pose is unavailable, fall back cleanly to trajectory + interaction features.
  - Extract engineered kinematic features: wrist velocity/acceleration, arm extension, hand-to-vehicle distance, body bend, torso orientation, relative hand position, pose confidence.

### Phase 5 — Temporal Windows & Leakage-Safe Dataset Pipeline
**Goal:** Build training/evaluation datasets (`features.parquet`) from annotated clips.
- **`src/behaviour/windows.py` + `scripts/extract_features.py`:**
  - Configurable sliding windows (30 frames / 60 frames, configurable stride & sampling rate) producing flat feature columns + sequence tensors in `features.parquet`.
- **Leakage-Safe Splitting:**
  - Enforce **session-wise, actor-wise, and location-wise** train/validation/test splits (never random frame-level splitting).
  - Add Cohen's kappa calculation script for dual-annotated subset agreement.

### Phase 6 — Behaviour Models & Feature Ablations *(Local + Colab)*
**Goal:** Train and compare models in strict PRD order across feature sets (`Trajectory only`, `Trajectory + interaction`, `Trajectory + pose`, `Trajectory + interaction + pose`).
1. **Random Forest** (`src/behaviour/random_forest.py`) — local baseline
2. **XGBoost** (`src/behaviour/xgboost_model.py`) — local
3. **LightGBM** (`src/behaviour/lightgbm_model.py`) — local
4. **XceptionTime** (`src/behaviour/xceptiontime.py` + `scripts/train_xceptiontime.py`) — trained on **Colab GPU**
5. **ST-GCN** *(Optional, only after core pipeline is stable and if resources permit)*
- Record precision, recall, F1, PR-AUC, ROC-AUC, FPR, FNR, confusion matrix, and inference latency/FPS.

### Phase 7 — Calibration, Risk Score, Hysteresis & Alerts
**Goal:** Convert model probabilities into stable, interpretable, non-accusatory alerts.
- **`src/risk/calibration.py`:** Evaluate Platt scaling vs Isotonic regression on validation data only.
- **`src/risk/scoring.py`:** Produce calibrated `0–100` risk score (`0–30 Normal`, `31–60 Unusual`, `61–80 Suspicious`, `81–100 High-risk` initial thresholds, tuned on validation set only) combining calibrated probability, observable evidence tags, and quality indicators.
- **`src/risk/hysteresis.py`:** Require `N` consecutive high windows to trigger an alert and `M` consecutive low windows to clear it (prevents flickering).
- **`src/alerts/manager.py`:** Output `alerts.jsonl` + short saved evidence MP4 clips around each alert, always setting `"human_review_required": true` and using phrasing like `"Suspicious behaviour risk — human review required"`.

### Phase 8 — Streamlit Demo UI & Full S1 Evaluation
**Goal:** End-to-end interactive demo and complete research validation on unseen sessions/actors/locations.
- **`app/streamlit_app.py`:** Video upload, enhancement/tracker/confidence selection, live processing status, annotated video playback, track IDs, risk score timeline, observable evidence tags, saved alert clips, and summary metrics (zero identity recognition).
- Measure **false alarms per hour** on continuous normal footage and **alert delay**.
- Complete mandatory ablations (Raw vs Classical vs Learned enhancement; Clear vs Blur vs Low-light; feature subsets; model comparison).

### Phase 9 — Scenario S2: Moving Dashcam Ego-Motion Compensation *(After S1 Is Stable)*
**Goal:** Handle camera motion in creeping/moving dashcam clips.
- **`src/ego_motion/compensation.py`:** Lucas-Kanade optical flow + background feature selection (masking out foreground detections) + RANSAC affine transform (homography only where justified), outputting transform quality/confidence plus raw vs compensated coordinates.
- Run mandatory **Ego-motion OFF vs ON** ablation on S2 clips.

---

## Part 2: Everything Needed From You (Data, Videos, Annotations & Tools)

Use this checklist as you record, prepare, and organize your data.

### 1. Immediate Test Clip (Needed for Phase 2 Validation)
You can send this as soon as you capture or find one:
- **1–2 short real dashcam videos** (`.mp4`, ~30 sec to 2 min each)
- **Scene:** Parked/static dashcam (S1), preferably night or low-light, with at least 1–2 parked cars and 1–2 people walking near/past them
- **Purpose:** Verify real-world YOLOv8n detection, ByteTrack ID stability, blur scoring, and enhancement speed (`none` vs `classical_fast` vs `classical`) before we rely on those tracks for trajectory math

### 2. Optional Detection/Enhancement Evaluation Subset (For Enhancement Ablation)
To scientifically claim whether enhancement helps detection (PRD Section 17), we cannot use pixel metrics—we need object-detection ground truth on real night/blur frames:
- **~100–300 sampled frames** (extracted from your real clips across **clear, blurry, and low-light** conditions)
- **Bounding-box annotations** in CVAT (YOLO or COCO format) for `person` and vehicle classes (`car`, `bicycle`, `motorcycle`, `bus`, `truck`)
- **Purpose:** Measure `mAP`, `precision`, `recall`, and `person recall by blur range` for Raw vs Classical vs Learned enhancement

### 3. Main S1 Behaviour Dataset (Needed for Phases 5–8)
Because no public dataset matches this exact dashcam scenario, **staged S1 recordings** are required. Plan your shoots around these requirements:

#### A. Diversity Requirements
- **Lighting:** Both **daytime** and **night / low-light** (streetlights, dimly lit parking, headlights)
- **Locations:** At least **3+ distinct locations** (different parking areas, residential streets, roadside spots) so one location can be held out strictly for testing
- **Actors:** Multiple **volunteer actors** wearing varied clothing (hoodies, jackets, dark/light clothes) so actor-wise splits are possible
- **Camera Setup (S1):** Stationary/parked camera mounted in dashcam position inside a car (keep consistent FPS like 25–30 FPS and 720p/1080p)

#### B. Required Behaviour Categories to Record
| Category | What to Act / Capture | Why Needed |
| :--- | :--- | :--- |
| **Normal** | Walking past parked cars; car owner returning, unlocking, and entering/leaving naturally; crossing road; standing/waiting away from cars | Baseline negative class |
| **Suspicious-Associated (Staged)** | Repeatedly approaching and retreating from a parked car; prolonged loitering/staying right next to a car; circling/moving around a vehicle; reaching hand toward door handle/window/mirror area | Positive observable behaviour class (staged, non-criminal) |
| **Hard Negatives** | Running past to catch a bus; bending/looking on the ground near a car for a dropped key/item; waiting for a friend near parked cars; checking phone/tie in car window reflection | Crucial to prevent false alarms on benign unusual movements |
| **Continuous Normal Footage** | Longer uninterrupted recordings (e.g., 15–60+ min total across sessions) of normal street/parking activity | Needed to compute **false alarms per hour** |

#### C. Recording Metadata Log (Keep a Simple CSV/Sheet!)
For **every video file** you record, log these columns from day one:
- `video_filename`
- `scenario` (`S1_static` or `S2_moving`)
- `session_id` (e.g., `sess_01`, `sess_02`)
- `location_id` (e.g., `loc_parking_a`, `loc_street_b`)
- `actor_ids` (e.g., `actor_1,actor_2` — anonymized IDs, not real names)
- `lighting` (`day`, `dusk`, `night_lit`, `night_dark`)
- `behaviour_category` (`normal`, `suspicious_associated`, `hard_negative`, `continuous_normal`)
- `notes` (any camera vibration, occlusion, rain, glare)

> **Why this matters:** PRD Section 13 strictly forbids random frame-level train/test splitting. We will use your metadata log to split cleanly by **session, actor, and location**.

### 4. CVAT Annotations (Needed for Training & Evaluation)
Use **CVAT** (cloud or local Docker) on your recorded S1 clips to export:
1. **Track & Association Labels:** Person tracks + vehicle tracks + which vehicle a person is interacting with (or verify/correct tracks exported by our pipeline to save time).
2. **Temporal Behaviour Windows:** Start frame → End frame for each person track segment.
3. **Behaviour Primitives:** `approach`, `retreat`, `prolonged_stay`, `repeated_approach_retreat`, `movement_around_vehicle`, `reaching_toward_vehicle`, `stopping_near_vehicle`, `leaving_after_interaction`.
4. **Window Class Label:** `normal`, `suspicious_associated`, or `hard_negative`.
5. **Dual-Annotator Subset:** Ask a second person to independently annotate **~10–20% of the clips** so we can report **Cohen's kappa** inter-annotator agreement.

### 5. S2 Moving Dashcam Clips (Needed Later — Phase 9 Only)
Do **not** prioritize this until S1 is working end-to-end:
- Low-speed driving / creeping dashcam clips passing parked vehicles with pedestrians (normal + staged behaviours) to test Lucas-Kanade + RANSAC ego-motion compensation.

### 6. Optional Learned Enhancement Data (`NeuroLux-v2`)
Only needed if you decide to train/plug in a learned low-light enhancer:
- Your `Neuro_final.ipynb` code or model architecture + trained `.pt`/`.pth` checkpoint (or paired/unpaired low-light training images for Colab).

### 7. Ethics, Consent & Privacy Requirements
- **Written consent** from every volunteer actor before recording.
- **No face recognition or identity features** anywhere in datasets or code.
- **Privacy protection:** Do not upload unanonymized raw videos of random bystanders to public repositories or share externally.

### 8. Accounts & Infrastructure Setup
- **GitHub:** Private repository linked to `d:\dashcam_pipeline` (only code, configs, docs, tests, small sample configs—never large `.mp4` or `.pt` weights).
- **Google Drive:** Create `MyDrive/dashcam_project/` with `data/raw/`, `data/processed/`, `data/annotations/`, `models/`, and `outputs/`.
- **Google Colab:** Connected to your Google Drive for `XceptionTime` training and heavy GPU runs.
- **CVAT:** Account or local Docker instance ready when you begin annotating your first S1 clips.

---

## Part 3: Local vs. Colab Split (Quick Reference)

| Task | Where to Run | Reason |
| :--- | :--- | :--- |
| Code editing, unit tests, YAML configs, Git | **Local** | Fast iteration in `d:\dashcam_pipeline` |
| Short video testing, YOLOv8n + ByteTrack, YOLO-Pose | **Local (GTX 1650 4 GB)** | Sufficient VRAM for inference on single clips |
| Trajectory, interaction, windowing (`features.parquet`) | **Local** | CPU/pandas/numpy tasks |
| Random Forest, XGBoost, LightGBM training | **Local** | Fast tabular training |
| Batch processing hours of video / multi-mode ablations | **Colab GPU (T4/L4)** | Faster batch throughput & Drive storage |
| `XceptionTime` (and optional `ST-GCN` / `NeuroLux-v2`) training | **Colab GPU** | PyTorch deep learning training |
| Calibration, hysteresis, alert generation, Streamlit UI | **Local** | Lightweight + local browser demo |
