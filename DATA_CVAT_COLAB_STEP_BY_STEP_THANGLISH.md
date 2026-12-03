# Data Collection, Balance Work, Dataset Sources, Templates, CVAT & Google Colab — Updated Plan (Thanglish)

Intha document-la **project-la ipo enna balance irukku**, **neenga aduthu step-by-step enna pannanum**, aprm **dataset templates, sources, CVAT & Colab commands** ellame clear-a update pannirukken.

---

## Part 0: Project Status & Balance Enna Irukku? (Must Read First!)

### A. Already Complete Panna Code (Phases 1–9 Done — 40 / 40 Unit Tests PASS)
All core engineering modules build panni test panniyachu:
- **Enhancement (`src/enhancement/`):** `none`, `classical_fast`, `classical`, `hatre`, + optional `learned` fallback
- **Detection & Tracking (`src/detection/`, `src/tracking/`):** `YOLOv8n` + `ByteTrack` / `BoT-SORT` + track quality diagnostics
- **S2 Ego-Motion (`src/ego_motion/compensation.py`):** Lucas-Kanade + RANSAC affine compensation + `OFF vs ON` ablation (`2026_05_21_204453_00.MP4`-la verify panniyachu)
- **Features & Pose:** `trajectories.csv`, `interactions.csv`, `pose_features.csv` (`2026_05_21_203353_00.MP4` S1 clip-la `93.69%` usable pose rate verify panniyachu), & `features.parquet` temporal windows
- **Model Training & Eval Scripts (`src/behaviour/`, `scripts/`):** `Random Forest`, `XGBoost`, `LightGBM`, `XceptionTime`, 4 feature-set ablations, Cohen's kappa script
- **Risk, Calibration, Hysteresis & Alerts (`src/risk/`, `src/alerts/`):** Platt/Isotonic calibration, `0–100` risk score, `N`-high/`M`-low hysteresis, `alerts.jsonl` + clip saver
- **Streamlit Demo UI (`app/streamlit_app.py`):** Full browser demo ready (`streamlit run app/streamlit_app.py`)

---

### B. Balance Irukurathu (Remaining Work Before Final Submission)
Code infrastructure ready — ipo balance irukurathu **Data, Real Model Training, and Final Research Evaluation** thaan:

1. **S1 Staged Dataset Collection (Unga Side):**
   - `normal`, `suspicious_associated`, `hard_negative`, & `continuous_normal` clips across day + night, 3+ locations, multiple consented actors + metadata CSV.
2. **CVAT Annotations (Unga Side):**
   - Person/vehicle boxes & associations, temporal start–end behaviour windows, primitives, class labels + 10–20% dual-annotator subset (Cohen's kappa) + optional 100–300 detection frames (raw vs enhanced `mAP`/recall prove panna).
3. **Real Model Training & Calibration (Namma Together):**
   - **Local:** `scripts/train_baselines.py` run panni `Random Forest`, `XGBoost`, `LightGBM` train pannuvom across all 4 feature sets (`Trajectory only`, `+Interaction`, `+Pose`, `Full`) + Platt vs Isotonic calibration & threshold tuning (validation set mattum use panni).
   - **Colab GPU:** `scripts/train_xceptiontime.py` run panni `XceptionTime` train pannuvom (`ST-GCN` / `NeuroLux-v2` optional only if time/resources iruntha).
4. **Final Unseen Evaluation & Ablation Report (Namma Together):**
   - Unseen session/actor/location test metrics (`F1`, `PR-AUC`, `ROC-AUC`, `confusion matrix`)
   - **False alarms per hour** on `continuous_normal` footage + **alert delay**
   - Mandatory ablations: `Raw vs Classical vs HATRE`, `Clear vs Blur vs Low-light`, `4 feature subsets`, `Ego-motion OFF vs ON`, `RF vs XGBoost vs LightGBM vs XceptionTime`
   - Trained `.joblib` model-a Streamlit UI-la load panni final demo verify pannuvom!

---

### C. What YOU Have To Do Next (Simple 6-Step Action Checklist)
| Step | Enna Pannanum? | Priority |
| :---: | :--- | :---: |
| **1** | **Code-a GitHub-ku Push Pannunga** (`.gitignore` already big files-a skip pannum) + Google Drive folders create pannunga | Immediate |
| **2** | **Colab-la Full 60s S1 & S2 Clips Run Panni Check Pannunga** (`2026_05_21_203353_00.MP4` & `2026_05_21_204453_00.MP4` full 1200 frames GPU-la fast-a paaka) | Immediate |
| **3** | **Local Streamlit UI-la Test Panni Paakunga** (`streamlit run app/streamlit_app.py`) — UI flow comfortable-a irukka nu verify panna | Immediate |
| **4** | **Staged S1 Clips Record Pannunga + Metadata CSV Fill Pannunga** (3+ locations, day+night, 4 categories, volunteer consent) | Main Task |
| **5** | **CVAT-la Annotate Pannunga + 10–20% Friend Dual-Annotation** (`window_labels_template.csv` format-la export) | After Step 4 |
| **6** | **Local Baselines + Colab XceptionTime Train Panni Final Ablations Run Pannuvom** (enaku dataset/labels ready aanathum anuppunga) | Final Phase |

---

Intha document-la keela ellathukum detailed steps irukku:
1. **Part 1:** S1 Videos Epudi Record Pannanum (Shooting Plan + Consent)
2. **Part 2:** Dataset Templates (`annotations_metadata_template.csv`, `window_labels_template.csv`)
3. **Part 3:** Public Dataset Sources (Ethu use aagum, ethu use aagathu)
4. **Part 4:** CVAT Annotation Epudi Pannanum (Click-by-click steps + Cohen's kappa)
5. **Part 5:** Google Colab-la Ipo & Later Enna Pannanum (Exact commands)

---

## Part 1: S1 Parked/Static Dashcam Videos — Epudi Record Pannanum?

Namma first target **S1 (parked / stationary car dashcam)**. Car move aagama oru edathula park panni record pannanum.

### Step 1.1: Camera & Recording Settings
- **Camera placement:** Dashcam normal-a windshield-la fix panni irukura mathiri park panni vachirunga (car engine off/parked, camera shake aaga koodathu).
- **Resolution & FPS:** `1080p` (or `720p`) at `25–30 FPS` podhum. (`2K/2560x1440` venumnaalum okay, aana file size perusa irukkum & CPU slow aagum.)
- **Clip length:** Oru clip `30 seconds to 2 minutes` irukura mathiri short clips-a edunga (long continuous normal clips mattum `10–20 minutes` edukkalam).
- **Distance:** Target parked cars & walking people camera-la irunthu `3 meters to 15 meters` distance-la clear-a theriyura mathiri park pannunga (romba dooram-na person box height `< 80 px` aagi pose miss aagum).

### Step 1.2: Variety Rules (Leakage Illama Train/Test Split Panna Romba Mukkiyam)
Oru same road-laye, oru same actor-a mattum vachu ella video-vum edukka koodathu. Minimum ithai target pannunga:
- **Locations:** Minimum **3 different locations** (e.g., `loc_parking_a` apartment parking, `loc_street_b` roadside, `loc_mall_c` open lot). Appothaan 1 full location-a unseen test set-ku vaika mudiyum!
- **Actors (Volunteers):** Minimum **3–5 different friends/volunteers** (vere vere dress — dark shirt, bright shirt, hoodie, etc.).
- **Lighting:** Every location-layum **Day** + **Night (street light / dim light)** rendum edunga.

### Step 1.3: Enna Enna Scenes Act Panni Record Pannanum? (Shot List)
**4 categories** record pannanum. Warning: **actual crime mathiri illama, observable behaviour mattum stage pannunga.**

#### 1. `normal` (Normal Daily Behaviour — Target: 15–25 clips)
- Person parked car pakkathula road-la **straight-a nadanthu porathu** (stop aagama).
- Car **owner vanthu** key/remote-la car open panni, door open panni ulla yerurathu / veliya varrathu.
- Road cross panrathu, car-ku konjam thalli phone pesittu porathu.

#### 2. `suspicious_associated` (Staged Observable Risk Behaviours — Target: 15–25 clips)
- **Repeated approach & retreat:** Parked car kitta vanthu paathutu thirumbi thalli porathu, marubadiyum kitta varrathu (2–3 times).
- **Prolonged stay (loitering near vehicle):** Car door / window pakkathulaye `5–15 seconds` mela ninnukittu suthi muthi paakurathu.
- **Movement around vehicle:** Parked car-a front → side → back nu suthi varrathu.
- **Reaching toward vehicle:** Door handle, side mirror, or window pakkam kai neetura mathiri act panrathu (real-a damage/unlock panna vendam, just reaching motion).

#### 3. `hard_negative` (False Alarm Varama Irukka Romba Mukkiyam — Target: 10–15 clips)
Look-wise suspicious mathiri theriyum, aana real-a normal-ana vishayam:
- Bus/auto pidikka car pakkathula **vegama odurathu**.
- Parked car pakkathula keela **dropped key / coin / phone thedurathu** (bending + staying near car).
- Friend varrathukaga parked car pakkathula **wait panrathu / phone paakurathu**.
- Car glass reflection-la **hair / shirt check panrathu**.

#### 4. `continuous_normal` (False Alarm Per Hour Check Panna — Target: 30–60 mins total)
- Car-a park panni dashcam ON panni vittudunga (`10–15 min` clips × 3–4 times, day + night) — normal street traffic & walking people varra mathiri. Ithula false alarm ethana varuthu nu count pannuvom.

### Step 1.4: Ethics, Consent & Privacy Checklist
- Every volunteer friend kitta oru simple **written consent** sign vaangunga (below template use pannalam).
- Unrelated public road people faces/number plates public GitHub-la podathinga (Google Drive private-la vainga).

#### Simple Volunteer Consent Note Template (Text):
```text
I, [Volunteer Name], voluntarily consent to be recorded in staged parking/street video clips for the academic/research Dashcam Suspicious Behaviour Risk Analysis prototype. I understand these videos will be stored privately, used only for computer-vision research/evaluation (no face recognition or identity tracking), and will not be published publicly without anonymization.
Signature & Date: ____________________
```

---

## Part 2: Ready-Made Dataset Templates (Repo-La Save Pannirukken)

Ungalukaga 2 ready-made CSV templates `data/` folder-la create pannirukken:

1. **Video Recording Metadata Log:** [data/annotations_metadata_template.csv](data/annotations_metadata_template.csv)
   Every video record panna udane ithula oru row add pannunga:
   - `video_filename` (e.g., `s1_sess01_loc01_susp_01.mp4`)
   - `scenario` (`S1_static` or `S2_moving`)
   - `session_id` (`sess_01`, `sess_02`, ...) — ore shooting session-ku same ID
   - `location_id` (`loc_parking_a`, `loc_street_b`, ...)
   - `actor_ids` (`actor_01`, `actor_02`, ... — real names vendaam!)
   - `lighting` (`day`, `dusk`, `night_lit`, `night_dark`)
   - `behaviour_category` (`normal`, `suspicious_associated`, `hard_negative`, `continuous_normal`)
   - `duration_sec`, `fps`, `camera_angle`, `consent_signed`, `notes`

   **Naming Tip:** File name-laye info vainga:
   `s1_<session>_<location>_<lighting>_<category>_<num>.mp4`
   Example: `s1_sess01_locA_night_susp_01.mp4`

2. **Behaviour Window Labels Template:** [data/window_labels_template.csv](data/window_labels_template.csv)
   Ithu direct-a namma `scripts/extract_features.py --labels ...` script-oda work aagum!
   Columns:
   `track_id, start_frame, end_frame, label, primitives, nearest_vehicle_id, annotator_id, notes`

---

## Part 3: Public Dataset Sources (Ethu Use Aagum, Ethu Use Aagathu?)

**Honest Truth (PRD Section 12):**
Public internet datasets-la **exact-a parked dashcam + car-side loitering/hard-negatives** irukkathu. Athunala main behaviour classifier-ku **namma staged S1 recordings compulsory**.

Aana **supplementary testing, low-light enhancement check, & detection evaluation-ku** intha free public datasets romba useful:

| Dataset | Link / Source | Namma Project-la Ethuku Use Pannalam? | Limitation (Why Not Main Behaviour?) |
| :--- | :--- | :--- | :--- |
| **ExDark** | GitHub (`cs-chan/Exclusively-Dark-Image-Dataset`) | Night/low-light object detection ablation (`none` vs `classical_fast` vs `hatre` `mAP` / person recall check panna — `People`, `Car`, `Bus`, `Motorbike`, `Bicycle` labels already irukku!) | Still images only, video tracking / behaviour illa |
| **BDD100K** | `bdd-data.berkeley.edu` (or Kaggle mirrors) | Real night dashcam driving clips (S2 ego-motion testing & night YOLO detection validation) | Mostly moving driving scenes, staged parked-car suspicious behaviour illa |
| **VIRAT Video Dataset** | `viratdata.org` | Person–vehicle interaction inspiration & extra pretraining/testing (people approaching cars, opening trunks, standing near parked cars) | High-angle CCTV view (dashcam windshield angle illa) |
| **LOL / DarkFace** | PapersWithCode / HuggingFace / Kaggle | Low-light enhancement (`classical_fast` vs `hatre` vs `NeuroLux-v2`) visual/detection comparison | Dashcam behaviour clips illa |
| **UCF-Crime** | `crcv.ucf.edu/projects/real-world/` / Kaggle | Extra anomaly reference (stealing/vandalism CCTV clips) | CCTV angle + noisy labels; dashcam S1 behaviour-ku direct substitute aagathu |

**Best Shortcut Recommendation:**
- Detection + Enhancement prove panna: **ExDark** (or unga own 100–300 CVAT-labelled frames) + **BDD100K night subset** podhum.
- Behaviour Model (`RF/XGBoost/LightGBM/XceptionTime`) train panna: **Unga own staged S1 dataset** thaan gold standard!

---

## Part 4: CVAT Annotation — Step-by-Step Guide

**CVAT** (`app.cvat.ai` free online or local Docker) open pannitu intha order-la pannunga:

### Step 4.1: CVAT-la Project Create Pannunga
1. **Projects → Create a new project** → Name: `Dashcam_S1_Behaviour`.
2. **Labels add pannunga:**
   - `person` (Track/Rectangle) — attributes: `behaviour_label` (`normal`, `suspicious_associated`, `hard_negative`), `primitives` (multi-select or text: `approach`, `retreat`, `prolonged_stay`, `repeated_approach_retreat`, `movement_around_vehicle`, `reaching_toward_vehicle`, `stopping_near_vehicle`, `leaving_after_interaction`), `interacting_vehicle_id` (number/text)
   - `car`, `motorcycle`, `bicycle`, `bus`, `truck` (Track/Rectangle)

### Step 4.2: Auto Pre-Annotation Run Pannunga (80–90% Time Save!)
Full-a kaiyala box varaiya vendam — namma script already build panniyachu:
1. First namma pipeline (`python -m src.pipeline --video ... --enhance classical_fast`) run panni `tracks.csv` edunga, aprm pre-annotation export run pannunga:
   ```powershell
   python scripts/export_cvat_preannotations.py --tracks data/interim/run1/tracks.csv --video data/raw/YOUR.mp4 --metadata-csv data/annotations_metadata_template.csv
   ```
   Ithu 2 files create pannum:
   - `cvat_preannotations.xml` (CVAT Task-la **Actions → Upload annotations → CVAT 1.1** nu import panna ella tracked boxes + IDs + attributes ready-a varum!)
   - `window_labels_draft.csv` (already `start_frame`, `end_frame`, `primitives`, `nearest_vehicle_id`, & draft `label` pre-fill aagi irukkum)
2. **CVAT-la Enna Check/Correct Pannanum:**
   - Missed boxes (dark bikes/distant person) iruntha add pannunga.
   - **Person–Vehicle Association:** Endha `person` box endha `car` kooda interact panranga nu `interacting_vehicle_id` attribute-la verify pannunga.
   - **Temporal Behaviour Windows:** `window_labels_draft.csv`-la exact `start_frame`, `end_frame`, & `label` (`normal` / `suspicious_associated` / `hard_negative`) confirm pannunga.

### Step 4.3: Inter-Annotator Agreement (Cohen's Kappa Check)
1. Total clips-la **10% to 20% clips** (e.g., 5–8 clips) eduthu unga friend kitta **independently** annotate panna sollunga (neenga label pannatha kaatama).
2. Rendu peroda window labels comparison panni **Cohen's kappa** calculate pannuvom (namma `scripts/evaluate.py`-la add pannuvom).

### Step 4.4: Optional 100–300 Frames Detection Subset (Enhancement Proof-ku)
- Night + Blur + Clear frames mix panni **100–300 frames** CVAT-la `person` + `car` bounding boxes mattum `YOLO 1.1` format-la export pannunga.
- Ithai vachu `none` vs `classical_fast` vs `hatre` mAP & person recall table scientifically generate pannalam!

---

## Part 5: Google Colab — Step-by-Step Guide (Ipo + Later)

### Phase A: Ipo Udane Colab-La Pannuvathu (Full 60s S1 & S2 GPU Inference Test)
Unga local PC-la PyTorch CPU-a irukkurathala, `2026_05_21_203353_00.MP4` (S1) & `2026_05_21_204453_00.MP4` (S2) (`2560x1440`, 1200 frames each) full-a Colab T4 GPU-la fast-a run panni check pannalam.

#### Step 1: Local Code-a GitHub-ku Push Pannunga
`d:\dashcam_pipeline` folder-la PowerShell open panni:
```powershell
git init
git add .
git commit -m "Phases 1-9 complete dashcam suspicious behaviour pipeline"
git branch -M main
git remote add origin https://github.com/<UNGA_USERNAME>/<UNGA_REPO>.git
git push -u origin main
```
*(Note: `.gitignore` already big `.mp4` videos, `.pt` weights, and `data/interim/` skip pannidum — code mattum safe-a push aagum.)*

#### Step 2: Google Drive Folders Ready Pannunga
Google Drive-la `MyDrive/dashcam_project/` create panni ithai upload pannunga:
- `MyDrive/dashcam_project/data/raw/2026_05_21_203353_00.MP4` (S1 clip)
- `MyDrive/dashcam_project/data/raw/2026_05_21_204453_00.MP4` (S2 clip)
- `MyDrive/dashcam_project/models/detector/yolov8n.pt` (optional — illana Ultralytics auto-download pannum)

#### Step 3: Colab Notebook Open Panni Run Pannunga
1. `colab.research.google.com` → New Notebook → **Runtime → Change runtime type → T4 GPU**.
2. Keela irukura cells-a one by one run pannunga:

**Cell 1 — Mount Drive & Clone Repo:**
```python
from google.colab import drive
drive.mount('/content/drive')

!git clone https://github.com/<UNGA_USERNAME>/<UNGA_REPO>.git /content/dashcam_pipeline
%cd /content/dashcam_pipeline
!pip install -q -r requirements.txt
```
*(Private repo-na GitHub Personal Access Token use pannunga: `https://<TOKEN>@github.com/...`)*

**Cell 2 — Full 60s S1 Clip GPU Pipeline Run (`hatre` / `classical_fast`):**
```bash
!python -m src.pipeline \
  --video "/content/drive/MyDrive/dashcam_project/data/raw/2026_05_21_203353_00.MP4" \
  --out "/content/drive/MyDrive/dashcam_project/outputs/colab_s1_hatre_full" \
  --weights "yolov8n.pt" \
  --enhance hatre \
  --imgsz 960 \
  --conf 0.25 \
  --device 0
```

**Cell 3 — Compare All 4 Enhancement Modes on GPU (`none` vs `classical_fast` vs `classical` vs `hatre`):**
```bash
!python -m src.compare_enhance \
  --video "/content/drive/MyDrive/dashcam_project/data/raw/2026_05_21_203353_00.MP4" \
  --out "/content/drive/MyDrive/dashcam_project/outputs/colab_s1_compare" \
  --max-frames 300 \
  --stride 2 \
  --device 0
```

**Cell 4 — S1 Pose + Trajectory + Interaction + Windows (`features.parquet`):**
```bash
!python scripts/extract_features.py \
  --tracks "/content/drive/MyDrive/dashcam_project/outputs/colab_s1_hatre_full/tracks.csv" \
  --video "/content/drive/MyDrive/dashcam_project/data/raw/2026_05_21_203353_00.MP4" \
  --fps 20 \
  --window-size 30 \
  --window-stride 10 \
  --device 0
```

**Cell 5 — Full 60s S2 Moving Clip + Ego-Motion Ablation (`2026_05_21_204453_00.MP4`):**
```bash
!python -m src.pipeline \
  --video "/content/drive/MyDrive/dashcam_project/data/raw/2026_05_21_204453_00.MP4" \
  --out "/content/drive/MyDrive/dashcam_project/outputs/colab_s2_fast_full" \
  --config configs/s2.yaml \
  --weights "yolov8n.pt" \
  --enhance classical_fast \
  --device 0

!python -m src.ego_motion.compensation \
  --video "/content/drive/MyDrive/dashcam_project/data/raw/2026_05_21_204453_00.MP4" \
  --tracks "/content/drive/MyDrive/dashcam_project/outputs/colab_s2_fast_full/tracks.csv" \
  --fps 20 \
  --ablation
```
Ithu mudinjathum Google Drive `outputs/colab_s1_hatre_full/annotated.mp4` & `outputs/colab_s2_fast_full/annotated.mp4`-a download panni video player-la full 60s clear-a paakalam!

---

### Phase B: Later Colab-La Pannuvathu (Model Training — S1 Dataset & CVAT Labels Ready Aanathum)
1. S1 clips record + CVAT annotate mudinja aprm, local-la `scripts/extract_features.py --labels ...` run panni `features.parquet` (plus merged `trajectories.csv`, `interactions.csv`, `pose_features.csv`) generate pannuvom.
2. Local-laye baselines train pannalam (`Random Forest`, `XGBoost`, `LightGBM` across 4 feature sets):
   ```powershell
   python scripts/train_baselines.py --features data/processed/features.parquet --out models/behaviour/baselines --group-col session_id
   ```
3. `features.parquet` + CSVs-a `MyDrive/dashcam_project/data/processed/`-la upload pannittu, Colab T4 GPU-la `!git pull` panni **`XceptionTime`** train pannunga:
   ```bash
   !python scripts/train_xceptiontime.py \
     --tracks "/content/drive/MyDrive/dashcam_project/data/processed/trajectories.csv" \
     --interactions "/content/drive/MyDrive/dashcam_project/data/processed/interactions.csv" \
     --pose "/content/drive/MyDrive/dashcam_project/data/processed/pose_features.csv" \
     --windows "/content/drive/MyDrive/dashcam_project/data/processed/features.parquet" \
     --out "/content/drive/MyDrive/dashcam_project/models/behaviour/xceptiontime" \
     --feature-set full \
     --group-col session_id \
     --epochs 30 \
     --device cuda
   ```
4. Trained checkpoints (`.joblib` / `.pt` + `.meta.json`) local `d:\dashcam_pipeline\models\behaviour\`-ku download pannitu, local Streamlit UI (`streamlit run app/streamlit_app.py`) la dropdown-la select panni final calibrated demo run pannalam!
