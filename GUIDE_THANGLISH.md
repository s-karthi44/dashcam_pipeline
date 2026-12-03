# Dashcam Suspicious Behaviour Project — Ipo Mudichathu, Colab Guide, Training & Unkitta Venum Things (Thanglish)

Intha document-la **ipo varaikum enna mudichirukkom**, **Google Colab-la neenga enna pannanum**, **training vela enna irukku & epudi pannanum**, aprm **unga kitta irunthu vera enna venum** ellame clear-a irukku.

---

## 1. Ipo Varaikum Namma Enna Mudichirukkom? (Current Status)

Namma [PRD_Antigravity_Dashcam_Suspicious_Behaviour.md](PRD_Antigravity_Dashcam_Suspicious_Behaviour.md) padi **Phase 1 (Modular Structure) + Phase 3 (Trajectory & Interaction)** code build panni verify panniyachu:

1. **Clean Project Structure & Configs Ready:**
   - `configs/default.yaml`, `configs/s1.yaml` (static camera), `configs/s2.yaml` (moving camera — later)
   - `.gitignore` (big videos, `.pt` checkpoints, outputs GitHub-ku pogaama irukka), `pyproject.toml`, `requirements.txt`, `README.md`
2. **Enhancement Module (`src/enhancement/`):**
   - `none`, `classical_fast`, `classical`, `blur_score` (`classical.py`)
   - `learned.py`: Optional `LearnedEnhancer` wrapper ready (checkpoint illana crash aagathu, safely fallback aagum)
3. **Detection & Tracking (`src/detection/`, `src/tracking/`):**
   - `YOLODetector` (`src/detection/yolo.py`) — `yolov8n.pt` (`models/detector/yolov8n.pt`) vachu `person, bicycle, car, motorcycle, bus, truck` detect pannum
   - `ByteTrackWrapper` & `BoTSORTWrapper` (`src/tracking/`)
   - Track quality diagnostics (`src/utils/metrics.py`) — duplicate IDs, short tracks, fragmentation, lost tracks check pannum
4. **Trajectory & Person–Vehicle Interaction (`src/trajectory/`, `src/interaction/`):**
   - `src/trajectory/features.py` -> `trajectories.csv` (`center_x, center_y, dx, dy, speed, acceleration, direction, direction_change, dwell_time, stop_duration, movement_duration, approach_retreat_trend`)
   - `src/interaction/person_vehicle.py` -> `interactions.csv` (nearest vehicle ID, edge distance, approach/retreat speed, dwell time near vehicle, repeated approach/retreat count — strict-a `track_id` mattum use pannum, face/identity illa)
5. **Installed & Tested:**
   - `ultralytics` (`8.4.220`) & `lap` (`0.5.14`) install panniyachu.
   - `python -m pytest -v` run panni **22 / 22 tests PASS** aayiduchu (`5.23s`).
   - Sample synthetic video `data/raw/test_night.mp4` (`--max-frames 30 --device cpu`) run panni `detections.csv`, `tracks.csv`, `annotated.mp4`, `summary.json`, `trajectories.csv` (92 rows), `interactions.csv` (64 rows) ellaame generate panni check panniyachu.

---

## 2. Google Colab-La Neenga Ipo Enna Pannanum?

### Mukkiyamana Vishayam:
- **Ipo udane Colab-la entha model training-um illa!** Yen-na training panna namma kitta innum real S1 recorded videos + CVAT labels illa.
- Aana neenga **Colab + GitHub + Google Drive setup** ipo ready panni vachikalam. Unga local PC-la `torch` ipo `2.11.0+cpu` version-a irukkurathala, periya real videos-a fast-a run panna **Colab T4 GPU** romba useful-a irukkum.

### Colab Step-by-Step Setup:

#### Step A: GitHub & Google Drive Ready Pannunga
1. **GitHub:** Oru private repo create pannunga (e.g., `dashcam-suspicious-behaviour`). Local `d:\dashcam_pipeline` folder-la irunthu code push pannunga.
   *(Note: `.gitignore` already big `.mp4` videos, `.pt` files, `data/interim/` ellathayum ignore pannidum — code mattum thaan GitHub-ku pogum.)*
2. **Google Drive:** Intha folders create pannunga:
   ```text
   MyDrive/dashcam_project/
   ├── data/
   │   ├── raw/            <-- Unga real & recorded videos inga podunga
   │   ├── processed/      <-- Later features.parquet inga poduvom
   │   └── annotations/    <-- Later CVAT exports inga poduvom
   ├── models/
   │   ├── detector/       <-- yolov8n.pt inga upload pannalam
   │   ├── enhancement/    <-- Optional NeuroLux-v2 weights (later)
   │   └── behaviour/      <-- Colab-la train panna XceptionTime weights inga save aagum
   └── outputs/            <-- Pipeline output CSVs & annotated videos
   ```

#### Step B: Colab Notebook Cells (Copy-Paste Panni Run Pannunga)
Colab open panni: **Runtime → Change runtime type → T4 GPU** select pannunga.

**Cell 1 — Google Drive Mount:**
```python
from google.colab import drive
drive.mount('/content/drive')
```

**Cell 2 — GitHub Repo Clone & Packages Install:**
```bash
!git clone https://github.com/<UNGA_USERNAME>/<UNGA_REPO>.git /content/dashcam_pipeline
%cd /content/dashcam_pipeline
!pip install -q -r requirements.txt
```
*(Naama local-la code update panni push pannathum, Colab-la just `!git -C /content/dashcam_pipeline pull` run panna podhum.)*

**Cell 3 — Test Pipeline Run (GPU `--device 0`):**
First Drive `data/raw/` la oru real video upload pannitu run pannunga:
```bash
!python -m src.pipeline \
  --video "/content/drive/MyDrive/dashcam_project/data/raw/clip1.mp4" \
  --out "/content/drive/MyDrive/dashcam_project/outputs/run1" \
  --weights "models/detector/yolov8n.pt" \
  --enhance classical_fast \
  --imgsz 960 \
  --conf 0.25 \
  --device 0
```
*(GitHub-la `models/detector/yolov8n.pt` push aagathu `.gitignore` nala — athunala `--weights "/content/drive/MyDrive/dashcam_project/models/detector/yolov8n.pt"` nu kudunga, illana Ultralytics auto-download pannum `--weights yolov8n.pt` kudutha.)*

**Cell 4 — Enhancement Comparison Run:**
```bash
!python -m src.compare_enhance \
  --video "/content/drive/MyDrive/dashcam_project/data/raw/clip1.mp4" \
  --out "/content/drive/MyDrive/dashcam_project/outputs/compare1" \
  --max-frames 300 \
  --device 0
```

**Cell 5 — Trajectory & Interaction Extract:**
```bash
!python -m src.trajectory.features \
  --tracks "/content/drive/MyDrive/dashcam_project/outputs/run1/tracks.csv" \
  --fps 30

!python -m src.interaction.person_vehicle \
  --tracks "/content/drive/MyDrive/dashcam_project/outputs/run1/tracks.csv" \
  --fps 30
```

---

## 3. Training Vela Iruka? Epudi Pannanum?

Project full-a edutha, **3 edathula** training question varum — athula ethu ipo venum, ethu venam nu paapom:

### A. YOLOv8n & YOLO-Pose (Detection & Pose)
- **Training thevai illa!** Pretrained `yolov8n.pt` & `yolov8n-pose.pt` direct-a use panrom.
- Night clips-la person detection romba miss aana mattum later fine-tune yosikkalam (first `compare_enhance` result paathutu decide pannuvom).

### B. NeuroLux-v2 (`learned` Enhancement — Optional)
- Already `classical_fast` & `classical` work aaguthu.
- Neenga `NeuroLux-v2` try panna virumbuna mattum, Colab GPU-la train panni `.pt` checkpoint-a `MyDrive/dashcam_project/models/enhancement/` la save pannanum; illana `classical_fast` vache full project mudikkalam.

### C. Behaviour Risk Model Training (**ITHU THAAN MAIN TRAINING WORK — Later Phase 6**)
Neenga S1 videos record panni CVAT-la annotate pannathuku aprm, namma `features.parquet` (30-frame / 60-frame windows) create pannuvom. Athuku aprm **strict-a intha order-la** train pannuvom:

1. **Local-la Train Pannuvathu (Fast — CPU/GTX 1650 podhum):**
   - **Random Forest** (Baseline 1)
   - **XGBoost** (Baseline 2)
   - **LightGBM** (Baseline 3)
   *(Intha 3-um tabular features mela fast-a train aagum — local scripts run panni baseline metrics eduppom.)*

2. **Colab GPU-la Train Pannuvathu (Main Deep Learning Training):**
   - **XceptionTime** (Main temporal sequence model — 30/60-frame time-series windows consume pannum):
     - Local-la generate panna `features.parquet`-a Google Drive `MyDrive/dashcam_project/data/processed/` la upload pannunga.
     - Colab-la `git pull` pannitu `scripts/train_xceptiontime.py` (naama later build pannuvom) run pannunga:
       - Dataset split strictly **session-wise / actor-wise / location-wise** (random split NEVER!).
       - Output checkpoint + config + validation metrics JSON-a directly `/content/drive/MyDrive/dashcam_project/models/behaviour/` la save pannunga.
     - Antha trained checkpoint-a local `models/behaviour/` ku download pannita, local pipeline & Streamlit UI-la work aagum!
   - **ST-GCN (Optional):** Core pipeline & XceptionTime stable aanathuku aprm, time iruntha mattum Colab GPU-la train pannalam.

---

## 4. Unga Kitta Irunthu Vera Enna Venum? (Complete Checklist)

### Priority 1 — Immediate-a Venum (Phase 2 Validation-ku):
- **1–2 Short Real Parked-Dashcam Clips (S1):**
  - Format: `.mp4`, Length: `30 sec – 2 min` each.
  - Night / low-light preferable (+ oru daytime clip irunthalum nallathu).
  - Scene-la minimum 1–2 parked cars + 1–2 walking people irukkanum.
  - **Why:** Synthetic video-la test panniachu; real footage-la ByteTrack ID switch aagutha, blur epudi irukku nu check pannathaan next steps strong-a irukkum.
- **GitHub Private Repo:** Code sync panna ready pannunga.

### Priority 2 — Optional Local GPU Setup:
- Unga laptop-la **GTX 1650 (4 GB)** irukku, aana ipo install aagi irukkara PyTorch `2.11.0+cpu` version (so `--device 0` local-la work aagathu, `--device cpu` thaan work aagum).
- Local-laye GPU speed venumna, oru clean `.venv` la CUDA PyTorch install pannalam (illana heavy runs ellam Colab T4 GPU-la run pannalam).

### Priority 3 — Main S1 Recording & Dataset (Behaviour Training-ku):
Neenga record panna plan panrapo intha rules follow pannunga:
1. **Diversity:**
   - **Day + Night/low-light** rendum record pannunga.
   - **3+ different locations** (test set-ku 1 full location unseen-a vaika).
   - **Multiple volunteer actors** (varied dress/appearance) + **written consent** vaangunga.
   - Camera static-a (parked car dashcam angle) irukkanum — S1 clips-la car move aaga koodathu.
2. **4 Required Scenarios:**
   - **Normal:** Car-a thaandi nadanthu porathu, owner vanthu car open panni yerurathu, road cross panrathu, wait panrathu.
   - **Suspicious-Associated (Staged):** Repeated-a car kitta vanthu thirumbi porathu (approach/retreat), car pakkathulaye romba neram nikkurathu (prolonged stay), car-a suthi varrathu, door/window/mirror pakkam kai neetura mathiri act panrathu.
   - **Hard Negatives (Romba Mukkiyam — False Alarm Avoid Panna):** Bus pidikka odurathu, car pakkathula keela vizhuntha key/porul thedurathu, friend-kaga car pakkathula wait panrathu.
   - **Continuous Normal Footage:** False alarms/hour measure panna 15–60+ mins continuous normal street/parking video.
3. **Metadata Sheet (Google Sheet / CSV):**
   - Every clip-kum: `video_filename, scenario(S1/S2), session_id, location_id, actor_ids, lighting(day/night), category(normal/suspicious_associated/hard_negative/continuous_normal)` note pannunga.
   - **Why:** Leakage illama **session-wise / actor-wise / location-wise** split panna ithu compulsory.

### Priority 4 — CVAT Annotations (Recording Mudinjathum):
- Person & vehicle track boxes + endha person endha vehicle kooda interact panranga nu associate pannunga.
- Behaviour window start frame → end frame mark panni primitive + class (`normal` / `suspicious_associated` / `hard_negative`) label pannunga.
- **10–20% clips** vera oruthar kitta independently annotate panna solli **Cohen's kappa** check pannuvom.
- **Optional (Enhancement Ablation-ku):** `Raw vs Classical` detection mAP/recall scientifically prove panna ~100–300 frames-la bounding box labels CVAT-la podunga.

### Priority 5 — Later Only (S1 Full-a Stable Aanathuku Aprm):
- **S2 Moving Dashcam Clips:** Slow-a car move aagura clips (ego-motion compensation build panni test panna).

---

## 5. Next Naan Enna Panna? (Unga Decision)
1. Neenga real S1 clip anuppura varaikum **wait pannalama**, illa
2. Next coding modules-a build panni ready vachidalama?
   - **Phase 4:** `src/pose/yolo_pose.py` (YOLO-Pose + automatic fallback when box is small/blurry)
   - **Phase 5:** `src/behaviour/windows.py` (30/60-frame temporal windows -> `features.parquet`)
   - **Phase 7:** Calibration + `0–100` Risk Score + Hysteresis + `alerts.jsonl` & clip saver

Reply pannunga — naan athuku etha mathiri continue panren!
