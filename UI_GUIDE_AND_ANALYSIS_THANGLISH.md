# Streamlit UI Guide & Real Video Analysis (Thanglish)

Intha document-la **namma Streamlit UI (`app/streamlit_app.py`) la enna enna irukku**, **ovvoru field-ayum epudi fill pannanum**, aprm **unga real S1 & S2 videos mela naama run panna complete analysis** ellame detailed-a irukku.

---

## Part 1: UI-a Epudi Open Pannanum?

`d:\dashcam_pipeline` folder-la PowerShell open panni run pannunga:
```powershell
streamlit run app/streamlit_app.py
```
Browser-la automatic-a `http://localhost:8501` open aagum.

---

## Part 2: Sidebar Fields — Enna Meaning & Epudi Fill Pannanum?

UI left sidebar-la **3 sections** irukku:

### Section 1: Video Input
1. **`Upload dashcam video`:**
   - Unga PC-la vera ethavathu `.mp4 / .avi / .mov / .mkv` video iruntha inga drag-and-drop pannalam.
2. **`Or select from data/raw/`:**
   - Already `data/raw/` folder-la irukura clips direct-a list aagum:
     - **S1 Parked Test-ku select pannunga:** `2026_05_21_203353_00.MP4`
     - **S2 Moving Test-ku select pannunga:** `2026_05_21_204453_00.MP4`
   *(Note: Upload & Select rendum kudutha, uploaded video first priority edukum. `data/raw/` clip use panna Upload-a empty-a vidunga.)*

---

### Section 2: Pipeline Configuration
1. **`Scenario` (`s1` / `s2`):**
   - **`s1`:** Car park panni irukkum pothu edutha clip (`2026_05_21_203353_00.MP4`). Ego-motion off-la irukkum.
   - **`s2`:** Car drive panni move aagum pothu edutha clip (`2026_05_21_204453_00.MP4`). Automatic-a Lucas-Kanade + RANSAC camera motion compensation run aagum.
2. **`Enhancement Mode`:**
   - `none`: Raw video apdiye (fastest, baseline comparison-ku).
   - **`classical_fast` (Recommended Default):** Speed + low-light detection balance nalla irukkum.
   - `classical`: Romba slow CPU-la (~3 sec/frame at 2K), still/short clip quality-ku mattum.
   - **`hatre`:** Headlight/shop glare control + temporal flicker-free smoothness (longer stable tracks, konjam extra CPU time edukum).
   - `learned`: Optional NeuroLux-v2 (checkpoint illana automatic-a `none`-ku fallback aagum).
3. **`Tracker` (`bytetrack` / `botsort`):**
   - Default **`bytetrack`** vainga (PRD primary tracker). `botsort` comparison test-ku mattum.
4. **`Detection Confidence` (`0.10 – 0.80`, Default `0.25`):**
   - `0.25`: Clean boxes, false positives kammi.
   - `0.15 – 0.20`: Dark/hidden bikes or distant people miss aana low panni paakalam (aana konjam extra noise boxes varalam).
5. **`Frame Stride` (`1 – 5`, Default `1`):**
   - `1`: Every frame process pannum — **tracking stability-ku ithaan best**.
   - `2` or `3`: Fast preview venumna mattum use pannunga (periya stride-la ByteTrack fragmentation koodum).
6. **`Max Frames (0 = full video)` (Default `120`):**
   - `120` = 20 FPS video-la `6 seconds` (local CPU-la ~1 min-la mudiyum).
   - `0` = Full 60s (`1200` frames) process pannum (Colab GPU-la fast-a pogum; local CPU-la ~10–15 mins aagum).
7. **`Device` (`cpu` / `0`):**
   - Ipo local Python-la `torch+cpu` irukurathala **`cpu`** select pannunga. (Colab GPU or local CUDA PyTorch setup panna **`0`** select pannalam.)

---

### Section 3: Pose, Model & Hysteresis
1. **`Enable YOLO-Pose` (Checkbox):**
   - **ON (`True`):** Person close-a irukura S1 clips-la hand/wrist/arm extension & body bend extract pannum (`models/pose/yolov8n-pose.pt` use panni). Person box `< 80px` height-na automatic-a safe fallback aagum.
   - **OFF (`False`):** Faster run venumna off pannunga.
2. **`Behaviour Model`:**
   - Currently trained `.joblib` model `models/behaviour/` la illathathala **"Observable Primitive Heuristic Preview (Untrained)"** kaatum — ithu observable movement cues (`prim_*`) vachu demo risk score calculate pannum.
   - Later neenga CVAT-labelled dataset vachu `Random Forest / XGBoost / LightGBM` train panna aprm, unga `.joblib` models inga dropdown-la varum!
3. **`Alert Threshold` (`60`) & `Clear Threshold` (`40`):**
   - `risk_score >= 60` iruntha high window-a count pannum; alert active aanathuku aprm `risk_score <= 40` ku keela pona clear count aagum.
4. **`Consecutive High Windows (N = 3)` & `Consecutive Low Windows (M = 5)`:**
   - Oru single spike window-la false alert varaama irukka, **continuous-a `N = 3` windows `>= 60` vantha thaan Alert Trigger aagum**.
   - Trigger aanathuku aprm **continuous-a `M = 5` windows `<= 40` vantha Alert Clear aagum**.

Click **`Run Analysis`**!

---

## Part 3: Recommended Settings to Test Right Now

### Test 1 — S1 Parked Video (`2026_05_21_203353_00.MP4`)
| Field | Value |
| :--- | :--- |
| Select from `data/raw/` | `2026_05_21_203353_00.MP4` |
| Scenario | `s1` |
| Enhancement Mode | `classical_fast` (or `hatre`) |
| Tracker | `bytetrack` |
| Detection Confidence | `0.25` |
| Frame Stride | `1` |
| Max Frames | `120` |
| Device | `cpu` |
| Enable YOLO-Pose | `Checked (ON)` |
| Behaviour Model | `Observable Primitive Heuristic Preview (Untrained)` |
| Alert / Clear / N / M | `60` / `40` / `3` / `5` |

### Test 2 — S2 Moving Video (`2026_05_21_204453_00.MP4`)
- Same settings, just change:
  - Select from `data/raw/`: `2026_05_21_204453_00.MP4`
  - Scenario: **`s2`**
  - Max Frames: `100`
  - Enable YOLO-Pose: `Unchecked (OFF)` (faster test)

---

## Part 4: Output Tabs — Enna Kaatum & Epudi Interpret Pannanum?

Run mudinjathum mela 4 KPI cards (`Pipeline FPS`, `Frames Processed`, `Unique Tracks`, `Alerts Triggered`) aprm **4 Tabs** varum:

1. **Tab 1 — `Annotated Video & Tracks`:**
   - `annotated.mp4` player + keela **`Inspect Annotated Frame` slider** irukkum.
   - *(Tip: Chrome/Edge browser sila neram OpenCV `mp4v` codec video-a black screen-a kaatum — appo keela irukura **`Inspect Annotated Frame` slider**-a drag panni every frame boxes & track IDs crystal-clear-a paakalam, or `annotated.mp4`-a VLC player-la open pannalam.)*
   - Right side table-la each `track_id`, `class`, `first_frame`, `last_frame`, `frames` count theriyum.
2. **Tab 2 — `Risk Score & Evidence`:**
   - X-axis = `window_start`, Y-axis = `risk_score (0–100)` line chart per `track_id`.
   - Table-la `risk_level` (`0–30 Normal`, `31–60 Unusual`, `61–80 Suspicious`, `81–100 High-risk`), `hysteresis_event` (`idle`, `triggered`, `ongoing`, `cleared`), and observable `evidence` tags kaatum.
3. **Tab 3 — `Alerts & Clips`:**
   - Hysteresis trigger aana alerts mattum inga card-a varum with `"Suspicious behaviour risk — human review required"`, JSON record, and saved short `.mp4` clip (`clips/alert_person_...mp4`).
4. **Tab 4 — `Metrics & Summary`:**
   - `summary.json` (`pipeline_fps`, `ms_per_frame`, `track_quality`), `Usable Pose Rate (%)`, and `S2` run-na **`Ego-Motion OFF vs ON`** speed comparison kaatum.

---

## Part 5: Real Video Complete Analysis (Unga Clips Mela Actual Results)

Naan unga 2 real videos melayum exact UI pipeline logic run panni edutha actual analysis keela irukku:

### Analysis A: S1 Parked Clip (`2026_05_21_203353_00.MP4`, `120` frames, `classical_fast`, `YOLO-Pose ON`)
- **Detection & Tracking:** `1.79 FPS` (`392.1 ms` enhance, `88.9 ms` detect, `1.1 ms` track), `11` unique tracks, `mean_track_length: 41.91` frames, `0` duplicate IDs.
- **YOLO-Pose Quality:** **`93.69%` usable pose rate** (`0.7289` mean confidence across `301` person rows).
- **Risk Scoring & Hysteresis (`24` temporal windows, Heuristic Preview):**
  - **`person #1`** (striped shirt walking past, frames `0–20`): `risk_score = 8.50` (**`Normal`**, `idle`).
  - **`person #3`** (near center scooter, frames `0–119`): `41.55 – 65.25` (**`Unusual` / `Suspicious`**, `idle` — `>= 60` consecutive 3 windows aagathathala **false alert trigger aagala**).
  - **`person #5`** (standing right near office, frames `3–119`): `8.50 – 41.55` (**`Normal` / `Unusual`**, `idle` — **0 false alerts**).
  - **`person #20`** (single window `26–51`): `risk_score = 85.55` (**`High-risk`**, `idle`) — **1-window spike-a Hysteresis (`N=3`) block panniduchu!**
  - **`person #15`** (getting onto center-right motorcycle, frames `54–119`): `65.25 → 91.50 → 91.50` (**`High-risk`**, **`triggered`** at window `74–105`) → generated `1` alert in [alerts.jsonl](file:///d:/dashcam_pipeline/data/interim/s1_run_fast/alerts.jsonl) + saved evidence clip [alert_person_15_f74_105.mp4](file:///d:/dashcam_pipeline/data/interim/s1_run_fast/clips/alert_person_15_f74_105.mp4)!
- **Key Takeaway (Honest Research Note):**
  `person #15` alert trigger aanathuku kaaranam ipo irukurathu **untrained `heuristic_primitive_preview`**. Normal-a scooter-la yerura oruthar approaching + arm/hand movement + leaving panrathala heuristic rules high score kuduthuchu. Later neenga staged S1 dataset + CVAT labels vachu **`Random Forest` / `XGBoost` / `XceptionTime`** train pannumbothu, normal scooter rider vs staged suspicious loitering difference-a model proper-a learn pannum!

### Analysis B: S2 Moving Clip (`2026_05_21_204453_00.MP4`, `100` frames, `classical_fast`, `Scenario = s2`)
- **Ego-Motion OFF vs ON:**
  - `valid_transform_rate: 1.0` (`100%`), `mean_transform_confidence: 0.7714`.
  - Overall `mean_speed`: `253.83 px/s` → **`177.77 px/s`** (`median`: `240.13` → **`138.10 px/s`**).
  - Person `mean_speed`: `326.85 px/s` → **`206.82 px/s`**.
  - Vehicle `mean_speed`: `212.87 px/s` → **`161.48 px/s`**.
- **Risk Scoring & Alerts (`10` windows):**
  - Scores ranged from `8.08` (**`Normal`**) to `58.76` (**`Unusual`**).
  - **`0` alerts triggered** (ellame `< 60` threshold keela `idle` state-laye irunthuchu).
