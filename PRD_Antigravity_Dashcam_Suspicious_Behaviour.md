# PRD --- Dashcam Suspicious Behaviour Risk Analysis System

## 1. Purpose

Build a modular AI system that processes low-light dashcam video,
detects and tracks people and vehicles, extracts observable movement and
interaction patterns, analyses behaviour over time, and produces a
calibrated **suspicious behaviour risk score** with evidence and an
optional alert.

The system must **not** identify a person as a thief or infer criminal
intent. The output must describe observable behaviour and state that
human review is required.

Primary research scenarios:

-   **S1:** parked/static dashcam or fixed camera --- implement first.
-   **S2:** moving/creeping dashcam --- implement after S1 is stable.

------------------------------------------------------------------------

## 2. Current Starting Point

The Claude-provided `dashcam_pipeline` ZIP has already implemented a
Phase 1--3 prototype:

``` text
Video
  ↓
Enhancement
  ↓
YOLOv8n detection
  ↓
ByteTrack tracking
  ↓
CSV outputs + annotated video
```

The ZIP contains:

``` text
dashcam_pipeline/
├── src/
│   ├── __init__.py
│   ├── enhance.py
│   ├── compare_enhance.py
│   └── pipeline.py
├── data/
│   └── raw/
│       └── test_night.mp4
├── yolov8n.pt
├── requirements.txt
└── README.md
```

Existing implementation includes:

-   `enhance.py`
    -   `none`
    -   `classical_fast`
    -   `classical`
    -   blur score
-   `pipeline.py`
    -   OpenCV video reading
    -   enhancement
    -   YOLOv8n
    -   ByteTrack
    -   `detections.csv`
    -   `tracks.csv`
    -   annotated MP4
    -   pipeline latency/FPS summary
-   `compare_enhance.py`
    -   raw vs classical_fast vs classical comparison

The ZIP README states that the current implementation was tested only on
a synthetic dark video made from a still image and has not yet been
validated on real dashcam footage.

**Important:** Antigravity must inspect and extend this implementation
rather than rebuilding these components unnecessarily.

------------------------------------------------------------------------

## 3. Product Goal

The final system should support:

``` text
Dashcam Video
    ↓
Frame Quality / Blur
    ↓
Low-Light Enhancement
    ↓
YOLO Detection
    ↓
ByteTrack
    ↓
Ego-Motion Compensation (S2)
    ↓
Trajectory Features
    ↓
Person–Vehicle Interaction
    ↓
YOLO-Pose
    ↓
Pose / Kinematic Features
    ↓
Temporal Window
    ↓
Behaviour Model
    ↓
Calibrated Risk Score
    ↓
Hysteresis
    ↓
Alert + Evidence + Saved Clip
```

Every major stage must have a clear input/output contract and must be
independently testable.

------------------------------------------------------------------------

## 4. Functional Requirements

### FR-01 --- Video Input

System shall accept:

-   MP4
-   common OpenCV-readable video formats
-   configurable FPS/resampling
-   configurable frame stride

The pipeline must expose:

-   source FPS
-   resolution
-   frame count where available
-   processed frames
-   total runtime
-   effective FPS

------------------------------------------------------------------------

### FR-02 --- Frame Quality

For every processed frame calculate a blur/quality score.

Initial blur metric:

``` text
Variance of Laplacian
```

Store the score with detection/tracking records.

------------------------------------------------------------------------

### FR-03 --- Enhancement

Enhancement must be pluggable.

Required modes:

``` text
none
classical_fast
classical
learned
```

`none` is the baseline.

The learned enhancer must be optional and must not break the rest of the
pipeline if its checkpoint is unavailable.

The existing classical enhancement implementation should be preserved
unless testing proves a change is necessary.

------------------------------------------------------------------------

### FR-04 --- Detection

Use the existing Ultralytics YOLOv8n detector initially.

Target classes:

-   person
-   bicycle
-   car
-   motorcycle
-   bus
-   truck

Detection output:

``` csv
frame,class,confidence,x1,y1,x2,y2,blur_score
```

The detector must be wrapped as a reusable Python module.

------------------------------------------------------------------------

### FR-05 --- Tracking

Use:

``` text
ByteTrack
```

as the first tracker.

BoT-SORT may be implemented later for comparison, especially for S2.

Tracking output:

``` csv
frame,track_id,class,confidence,x1,y1,x2,y2,blur_score
```

Track IDs must remain persistent as far as the tracker permits.

Track quality checks must include:

-   ID switches
-   lost tracks
-   track fragmentation
-   short tracks
-   duplicate IDs

------------------------------------------------------------------------

## 5. S1 and S2

### S1 --- Static/Parked Camera

S1 is the first implementation target.

Assumptions:

-   camera is stationary
-   background coordinates can directly support trajectory features
-   ego-motion compensation is bypassed

S1 must be stable before S2 begins.

### S2 --- Moving Dashcam

S2 adds camera-motion compensation.

Order:

``` text
Detection
→ Tracking
→ Ego-motion estimation
→ Compensation
→ Trajectory features
```

Do not calculate final movement interpretation from raw image
coordinates in S2 without compensation.

------------------------------------------------------------------------

## 6. Ego-Motion

Implement for S2:

-   Lucas-Kanade optical flow
-   background feature selection
-   RANSAC
-   affine transform initially
-   homography only where justified

Outputs:

-   camera-motion estimate
-   raw coordinates
-   compensated coordinates
-   transform quality/confidence

Provide an ablation:

``` text
ego-motion OFF
vs
ego-motion ON
```

------------------------------------------------------------------------

## 7. Trajectory Features

From persistent tracks calculate:

-   center x/y
-   dx
-   dy
-   displacement
-   speed
-   acceleration
-   direction
-   direction change
-   stop duration
-   movement duration
-   approach/retreat trend

Output:

``` text
trajectories.csv
```

Do not train the final behaviour classifier until trajectory extraction
is stable.

------------------------------------------------------------------------

## 8. Person--Vehicle Interaction

For relevant person and vehicle tracks calculate:

-   person-to-vehicle distance
-   nearest vehicle
-   distance change
-   approach speed
-   retreat speed
-   dwell time near vehicle
-   repeated approach
-   repeated retreat
-   time spent around vehicle
-   interaction start/end

The system must associate interactions with track IDs, not identity.

------------------------------------------------------------------------

## 9. Pose

Use Ultralytics YOLO-Pose.

For every person track:

-   detect keypoints
-   associate pose with track ID
-   calculate keypoint confidence

Pose must have gating.

If:

-   person bounding box is too small
-   keypoint confidence is too low
-   pose is unavailable

then use:

``` text
trajectory + interaction features
```

instead of failing the entire pipeline.

------------------------------------------------------------------------

## 10. Pose/Kinematic Features

Potential features:

-   wrist velocity
-   wrist acceleration
-   arm extension
-   hand-to-vehicle distance
-   body bend
-   torso orientation
-   relative hand position
-   pose confidence

Raw keypoints may be stored for debugging, but the classifier should
consume engineered features where practical.

------------------------------------------------------------------------

## 11. Behaviour Primitives

The system should model observable behaviour primitives such as:

-   approach
-   retreat
-   prolonged stay
-   repeated approach/retreat
-   movement around vehicle
-   reaching toward vehicle
-   stopping near vehicle
-   leaving after interaction

Do not label the primitive as proof of a crime.

------------------------------------------------------------------------

## 12. Dataset Strategy

There is no assumption that a public dataset exactly matches the target
scenario.

Own staged data is required for the main behaviour task.

### S1 recording target

Include:

-   day
-   night
-   multiple locations
-   multiple volunteer actors
-   different clothing/backgrounds
-   normal behaviour
-   suspicious-associated staged behaviour
-   hard negatives

Normal examples:

-   walking past
-   owner returning
-   waiting
-   crossing road

Suspicious-associated staged examples:

-   repeated approach/retreat
-   prolonged stay near car
-   moving around car
-   reaching toward car

Hard negatives:

-   running for a bus
-   looking for a lost item
-   waiting for someone

Continuous normal footage is required for false-alarm-per-hour
evaluation.

All volunteer recordings require written consent.

Shared data must be privacy-protected.

------------------------------------------------------------------------

## 13. Annotation

Use CVAT.

Annotation must support:

-   person/vehicle association
-   behaviour windows
-   behaviour primitives
-   normal/suspicious-associated labels
-   hard negatives

Dataset splits must be:

``` text
session-wise
actor-wise
location-wise
```

Never use random frame-level splitting.

A subset should be independently annotated by two annotators and
agreement measured using Cohen's kappa.

------------------------------------------------------------------------

## 14. Temporal Windows

Initial window sizes:

``` text
30 frames
60 frames
```

The windowing module must support configurable:

-   window size
-   stride
-   sampling rate

Output should be stored in an efficient format such as:

``` text
features.parquet
```

------------------------------------------------------------------------

## 15. Behaviour Models

Implement in this order.

### Baseline 1

Random Forest.

Purpose:

-   fast
-   interpretable
-   works well with small engineered datasets
-   establishes a strong baseline

### Baseline 2

XGBoost.

### Baseline 3

LightGBM.

### Main temporal model

XceptionTime.

The main temporal model should consume sequences/windows rather than
isolated frames.

### Optional

ST-GCN may be added only after the core pipeline is stable and only if
time/resources permit.

------------------------------------------------------------------------

## 16. Model Comparison

Mandatory comparison:

``` text
Trajectory only
Trajectory + interaction
Trajectory + pose
Trajectory + interaction + pose
```

Model comparison:

``` text
Random Forest
XGBoost
LightGBM
XceptionTime
```

Optional:

``` text
ST-GCN
```

------------------------------------------------------------------------

## 17. Enhancement Ablation

Evaluate:

``` text
Raw
vs
Classical enhancement
vs
Learned enhancement
```

The claim that enhancement improves detection must only be made if
supported by measured detection results.

Required metrics include:

-   person recall
-   precision
-   mAP where labels are available
-   performance by blur/quality range

Do not use the existing pixel-mask metrics as object-detection metrics.

------------------------------------------------------------------------

## 18. Risk Score

The final system must produce:

``` text
0–100 risk score
```

Initial conceptual levels:

``` text
0–30   Normal
31–60  Unusual
61–80  Suspicious
81–100 High-risk
```

These are initial values only.

Thresholds must be selected using the validation set and never tuned
using the final test set.

Risk score should combine:

-   calibrated model probability
-   observable evidence
-   confidence/quality indicators

Example evidence:

``` text
Repeated approach
Long dwell near vehicle
Decreasing distance to vehicle
Hand/vehicle proximity
Repeated movement around vehicle
```

------------------------------------------------------------------------

## 19. Calibration

Evaluate:

-   Platt scaling
-   isotonic regression

Select the calibration method using validation data.

The final score must be interpretable as a calibrated risk estimate, not
certainty of criminal behaviour.

------------------------------------------------------------------------

## 20. Hysteresis

Do not alert from a single high-scoring frame/window.

Implement:

``` text
N consecutive windows above threshold
→ alert

M consecutive windows below clear threshold
→ clear
```

N and M must be configurable.

This reduces alert flickering.

------------------------------------------------------------------------

## 21. Alert

Alert record must contain:

``` json
{
  "timestamp": "...",
  "person_id": 12,
  "risk_score": 78.4,
  "level": "Suspicious",
  "evidence": [
    "repeated_approach",
    "long_vehicle_dwell"
  ],
  "bbox": [x1, y1, x2, y2],
  "video_clip": "...",
  "human_review_required": true
}
```

Store alerts as:

``` text
alerts.jsonl
```

Save a short video clip around the alert.

Never display:

``` text
THIEF DETECTED
```

Use:

``` text
Suspicious behaviour risk — human review required
```

------------------------------------------------------------------------

## 22. Demo UI

Use Streamlit initially.

The UI should provide:

-   video upload
-   enhancement selection
-   confidence threshold
-   tracker selection
-   processing status
-   annotated video
-   tracked person/vehicle IDs
-   risk score
-   evidence
-   alert timeline
-   saved alert clips
-   metrics/summary

The UI must not contain identity recognition.

------------------------------------------------------------------------

## 23. Project Structure

Antigravity should maintain a clean structure similar to:

``` text
dashcam_suspicious_behaviour/
├── README.md
├── PRD.md
├── requirements.txt
├── pyproject.toml
├── .gitignore
├── configs/
│   ├── default.yaml
│   ├── s1.yaml
│   └── s2.yaml
│
├── src/
│   ├── __init__.py
│   ├── pipeline.py
│   │
│   ├── enhancement/
│   │   ├── __init__.py
│   │   ├── classical.py
│   │   └── learned.py
│   │
│   ├── detection/
│   │   └── yolo.py
│   │
│   ├── tracking/
│   │   ├── byte_track.py
│   │   └── bot_sort.py
│   │
│   ├── ego_motion/
│   │   └── compensation.py
│   │
│   ├── trajectory/
│   │   └── features.py
│   │
│   ├── interaction/
│   │   └── person_vehicle.py
│   │
│   ├── pose/
│   │   └── yolo_pose.py
│   │
│   ├── behaviour/
│   │   ├── primitives.py
│   │   ├── windows.py
│   │   ├── random_forest.py
│   │   ├── xgboost_model.py
│   │   ├── lightgbm_model.py
│   │   └── xceptiontime.py
│   │
│   ├── risk/
│   │   ├── calibration.py
│   │   ├── scoring.py
│   │   └── hysteresis.py
│   │
│   ├── alerts/
│   │   └── manager.py
│   │
│   └── utils/
│       ├── io.py
│       ├── metrics.py
│       └── logging.py
│
├── scripts/
│   ├── run_pipeline.py
│   ├── extract_features.py
│   ├── train_baselines.py
│   ├── train_xceptiontime.py
│   └── evaluate.py
│
├── data/
│   ├── raw/
│   ├── interim/
│   ├── processed/
│   └── annotations/
│
├── models/
│   ├── detector/
│   ├── enhancement/
│   ├── pose/
│   └── behaviour/
│
├── notebooks/
│   ├── validation/
│   └── experiments/
│
├── tests/
│   ├── test_enhancement.py
│   ├── test_detection.py
│   ├── test_tracking.py
│   ├── test_trajectory.py
│   └── test_risk.py
│
└── app/
    └── streamlit_app.py
```

------------------------------------------------------------------------

## 24. Data Contracts

### detections.csv

``` text
frame
class
confidence
x1
y1
x2
y2
blur_score
```

### tracks.csv

``` text
frame
track_id
class
confidence
x1
y1
x2
y2
blur_score
```

### trajectories.csv

Must contain at minimum:

``` text
frame
track_id
center_x
center_y
dx
dy
speed
acceleration
direction
direction_change
dwell_time
```

### features.parquet

Must contain:

``` text
track_id
window_start
window_end
trajectory_features
interaction_features
pose_features
quality_features
label
```

Use flat feature columns for classical models where practical.

------------------------------------------------------------------------

## 25. Execution Environment

### Local / Antigravity

Use Antigravity/local environment for:

-   repository development
-   Python modules
-   configuration
-   video processing
-   ByteTrack
-   trajectory extraction
-   interaction features
-   pose inference where GPU is available
-   feature generation
-   Random Forest
-   XGBoost
-   LightGBM
-   testing
-   Streamlit
-   Git

### Google Colab

Use Colab GPU for:

-   NeuroLux-v2 training if required
-   XceptionTime training
-   GPU-heavy experiments
-   model benchmarking
-   checkpoint generation

### Google Drive

Use Drive for:

-   datasets
-   checkpoints
-   trained models
-   large videos
-   experiment outputs

Do not make the production code depend on Colab-specific paths.

------------------------------------------------------------------------

## 26. Configuration

Do not hard-code paths, thresholds, or model locations.

Use YAML configuration.

Example:

``` yaml
video:
  stride: 1
  max_frames: null

detection:
  weights: models/detector/yolov8n.pt
  confidence: 0.25
  image_size: 960

enhancement:
  mode: classical_fast

tracking:
  type: bytetrack

pose:
  enabled: true
  min_box_height: 80
  min_keypoint_confidence: 0.40

behaviour:
  window_size: 30
  window_stride: 10

risk:
  alert_threshold: 60
  clear_threshold: 40
  consecutive_high: 3
  consecutive_low: 5
```

------------------------------------------------------------------------

## 27. CLI Requirements

At minimum:

``` bash
python -m src.pipeline \
  --video data/raw/video.mp4 \
  --out data/interim/run1 \
  --device 0
```

The command must support configuration overrides.

Examples:

``` bash
--enhance none
--enhance classical_fast
--enhance classical
--stride 2
--imgsz 960
--conf 0.25
--device cpu
```

------------------------------------------------------------------------

## 28. Testing Requirements

Every stage must be independently testable.

Minimum tests:

-   enhancement returns valid BGR uint8 image
-   detector returns valid boxes
-   tracker produces stable IDs on a simple test sequence
-   trajectory features do not contain NaN unexpectedly
-   interaction distances are non-negative
-   pose fallback works
-   temporal windows have correct shape
-   risk score remains within 0--100
-   hysteresis prevents one-frame alerts
-   alert JSON schema is valid

------------------------------------------------------------------------

## 29. Evaluation

### Detection

-   mAP
-   precision
-   recall
-   person recall by blur range
-   performance by box size

### Tracking

-   IDF1
-   ID switches
-   fragmentation
-   track survival

### Pose

-   usable-pose rate
-   mean keypoint confidence

### Behaviour

-   precision
-   recall
-   F1
-   PR-AUC
-   ROC-AUC
-   FPR
-   FNR
-   confusion matrix

### Operational

-   false alarms/hour
-   alert delay

### System

-   FPS
-   per-stage latency
-   total latency

------------------------------------------------------------------------

## 30. Mandatory Ablations

The final research implementation must support:

``` text
Raw vs enhanced
Clear vs blur vs low-light
Trajectory only
Trajectory + interaction
Trajectory + pose
Full feature set
Ego-motion OFF vs ON
RF vs XGBoost vs LightGBM vs XceptionTime
```

------------------------------------------------------------------------

## 31. Development Order

Antigravity must implement incrementally.

### Step 1

Inspect existing ZIP code.

Do not rewrite working code without a reason.

### Step 2

Clean the existing project and convert it into the target repository
structure.

### Step 3

Validate the existing video pipeline using a real short dashcam clip.

### Step 4

Validate:

``` text
video → enhancement → YOLO → ByteTrack
```

### Step 5

Generate and inspect:

``` text
detections.csv
tracks.csv
annotated.mp4
summary.json
```

### Step 6

Implement trajectory features.

### Step 7

Implement person--vehicle interaction.

### Step 8

Collect and annotate S1 behaviour data in parallel.

### Step 9

Implement YOLO-Pose and fallback.

### Step 10

Generate 30/60-frame temporal windows.

### Step 11

Train Random Forest baseline.

### Step 12

Train XGBoost and LightGBM.

### Step 13

Implement XceptionTime.

### Step 14

Implement calibration and 0--100 risk score.

### Step 15

Implement hysteresis.

### Step 16

Implement alerts and saved clips.

### Step 17

Implement Streamlit demo.

### Step 18

Run ablation experiments.

### Step 19

Evaluate on unseen session/actor/location data.

### Step 20

Add S2 ego-motion and compare raw vs compensated trajectories.

------------------------------------------------------------------------

## 32. Acceptance Criteria

The project is considered complete only when:

1.  A real dashcam video can be processed end-to-end.
2.  Person and vehicle detections are generated.
3.  Persistent track IDs are visible.
4.  `detections.csv` and `tracks.csv` are generated correctly.
5.  Trajectory features are generated.
6.  Person--vehicle interactions are measurable.
7.  Pose is available when image quality permits.
8.  Pose fallback works when pose is unreliable.
9.  Temporal windows are generated.
10. RF baseline is trained and evaluated.
11. XGBoost/LightGBM comparison is completed.
12. XceptionTime is evaluated.
13. Risk score is calibrated to 0--100.
14. Hysteresis prevents unstable alerts.
15. Alerts contain evidence and timestamps.
16. Alert clips are saved.
17. Streamlit demo works.
18. Evaluation uses leakage-safe splits.
19. Ablations are documented.
20. S1 is validated before S2 is treated as final.

------------------------------------------------------------------------

## 33. Research Integrity

Do not claim:

-   enhancement improves detection without comparison
-   behaviour model detects thieves
-   suspicious behaviour equals criminal activity
-   pose is always reliable
-   moving-camera trajectories are valid without ego-motion compensation

Use:

``` text
Suspicious behaviour risk
```

or:

``` text
Behaviour associated with potential vehicle-theft risk — human review required
```

The system is a decision-support/research prototype, not an autonomous
law-enforcement decision system.

------------------------------------------------------------------------

## 34. Antigravity Agent Rules

Antigravity must:

1.  Read this PRD before modifying code.
2.  Inspect the existing repository first.
3.  Preserve working modules.
4.  Avoid duplicate implementations.
5.  Keep enhancement, detection, tracking, features, models, risk, and
    UI modular.
6.  Never hard-code local/Colab paths.
7.  Add tests for every major module.
8.  Log experiment configuration.
9.  Save model metadata with checkpoints.
10. Never train/test using frame leakage.
11. Keep S1 and S2 clearly separated.
12. Never add face recognition or re-identification.
13. Never use identity attributes as behaviour features.
14. Never replace ByteTrack with a different tracker without documenting
    the reason.
15. Never jump directly to XceptionTime before the Random Forest
    baseline works.
16. Keep every major stage independently runnable.
17. Record latency and FPS.
18. Make failures explicit rather than silently producing invalid data.

------------------------------------------------------------------------

## 35. Definition of Done for Each Phase

A phase is not complete merely because code runs.

Each phase requires:

``` text
Implementation
+
Unit test
+
Small real-data validation
+
Saved output
+
Metrics/log
+
README/update
```

Only after those are satisfied should the next dependent phase begin.

------------------------------------------------------------------------

## 36. Immediate Task for Antigravity

Start with the existing `dashcam_pipeline` code.

Do NOT begin with pose, XceptionTime, or risk scoring.

First produce:

``` text
Real dashcam video
    ↓
enhancement
    ↓
YOLOv8n
    ↓
ByteTrack
    ↓
detections.csv
tracks.csv
annotated.mp4
summary.json
```

Then inspect tracking quality manually.

After stable tracking:

``` text
tracks.csv
    ↓
trajectory features
    ↓
person–vehicle interaction
```

This is the foundation for all later behaviour modelling.
