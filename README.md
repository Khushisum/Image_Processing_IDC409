# Image_Processing_IDC409: Face-Recognition Attendance Prototype

Recognise known faces in classroom images or video and write attendance (name, date, time) to a CSV file.
Course project for IDC409, Project 7 (Image Processing).

**Team:** [Khushi Kumari], [Archit Gandhi], [Chetna Gautam]

## How it works

frame → face detection (OpenCV YuNet) → pretrained CNN embedding (OpenCV SFace, 128 numbers) → classifier → known student or **Unknown** → **liveness check (live mode)** → attendance CSV

- No network is trained from scratch. Detection and embedding use pretrained models.
- Every classifier is "open-set": it is trained with an *Unknown* class, and it also answers *Unknown* when its confidence is below a threshold (`TAU`, default 0.5).
- A student is written to the attendance file only when at least 3 of the last 5 frames agree, and only once per day.
- Unknown faces go to a separate **review file** for the teacher to check manually.

## Repository layout

| Folder / file | Purpose |
|---|---|
| `notebooks/` | Step-by-step notebooks (run in order, see below) |
| `src/faceutils.py` | `FaceEngine` (detection, embedding, video processing) and simulated light/distance/blur conditions |
| `src/experiment.py` | Builds the shared enrol/test split and impostor pools |
| `src/models.py` | The classifiers and the open-set wrapper (`OpenSetModel`) |
| `src/attendance.py` | `AttendanceLog`: attendance CSV and review file |
| `reports/` | Small result tables (CSV) |
| `docs/` | Data sources log and privacy / data-handling note |
| `src/liveness.py` | Anti-spoofing checks: blink / head-turn challenge, glare and moire detection |
| `src/live_attendance.py` | Live webcam script: enrol a person, run attendance with liveness, log each attempt |

## Notebooks (run in this order)

1. `01_detection_embedding.ipynb`: downloads the pretrained models and extracts face embeddings.
2. `02_licensed_data_video_recognition.ipynb`: logs data provenance, processes video frames, and gives a first FAR/FRR test.
3. `03_shared_baseline_conditions.ipynb`: the shared data split and the training-free cosine-similarity baseline, tested under light, distance and angle.
4. `04_member_B_knn_logreg.ipynb`: kNN and Logistic Regression compared with the baseline, the unknown-face extension, and the attendance CSV demo.
5. `05_liveness_live_attendance.ipynb`: explains the liveness check and turns the live-run logs into the results table.

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install opencv-python-headless numpy pandas scikit-learn matplotlib requests pillow notebook ipykernel
jupyter notebook
```

Needs OpenCV 4.8 or later. `requirements.txt` lists the exact versions the team used.

## Data (not included in this repository)

`data/` is git-ignored, so it is never uploaded. Create it locally:

data/
models/ yunet.onnx, sface.onnx (downloaded by notebook 01)
test_faces/ one folder per person, with .jpg/.png photos (impostor / practice faces)
test_videos/ one clip per person: name.mp4 (real-condition clips: name__dim.mp4, name__far.mp4, name__side.mp4)


Sources used (public data only, no real student photos):
- Mixkit free-licence stock video clips (7 clips, one person each)
- Wikimedia Commons openly licensed photos (licence and author logged in `docs/data_sources.csv`)
- [Name, source and licence of the face-photo dataset used for the 59 impostor people]

See `docs/PRIVACY_AND_DATA_HANDLING.md` for the data-handling rules.

## Results (7 enrolled people, 450 test frames per condition)

Conditions dim, left-lit, right-lit, far, very far and blur are **simulated**. Angle uses the natural head movement in the clips.

| Model | Mean end-to-end | False accept rate (449 unseen faces) |
|---|---|---|
| Cosine baseline (threshold 0.363) | 0.932 | 0.000 |
| Logistic Regression (softmax) | 0.928 | 0.000 |
| kNN (k=3, cosine) | 0.935 | 0.187 |

## Liveness check and live attendance (Step 5)

Before attendance is written, the person must show they are physically present. A photo or a screen should not pass.

**How the check works.** All three checks must pass:
1. **Random challenge:** two steps in random order, `BLINK TWICE` and `TURN HEAD LEFT/RIGHT`. A photo cannot respond.
2. **Screen / print artefacts:** the face crop is checked for glare (many saturated pixels) and moire (a regular grid pattern from phone-screen pixels).
3. **Stable identity:** the recognised person must stay the same during the challenge. If it changes, the attempt restarts.

Only people who pass are written to `reports/attendance_live.csv` (name, date, time, confidence, model; once per day). Photo or video attempts and unknown faces go to `reports/needs_review_live.csv` for the teacher to check.

**Why it runs outside the notebook.** WSL cannot see the webcam and notebooks cannot show a live camera window, so the live script runs with normal Windows Python on a laptop with a camera.

### Setup (Windows)

```bash
pip install opencv-python numpy pandas
```

Use the standard `opencv-python` package here, not `opencv-python-headless`, because the live script opens a camera window. The models `data/models/yunet.onnx` and `data/models/sface.onnx` must exist (notebook 01 downloads them).

### Run

```bash
cd src                                              # [confirm: folder where live_attendance.py sits]
python live_attendance.py enrol YourName            # once, live, 15 samples
python live_attendance.py run --scenario real       # you, live (repeat about 10 attempts)
python live_attendance.py run --scenario phone_photo
python live_attendance.py run --scenario printed_photo
python live_attendance.py run --scenario video_replay
```

Each attempt is logged to `reports/liveness_trials.csv` with its scenario label. For attacks, hold your own photo or a video of yourself in front of the camera. Then open `05_liveness_live_attendance.ipynb`, which builds `reports/liveness_summary.csv` and the pass-rate chart.

### Results

For `real`, the pass rate is how often a genuine person is accepted (higher is better). For each attack, it is how often a fake is accepted (closer to 0 is better).

| Scenario | Attempts | Pass rate |
|---|---|---|
| real | [ ] | [ ] |
| phone_photo | [ ] | [ ] |
| printed_photo | [ ] | [ ] |
| video_replay | [ ] | [ ] |

Fill the table from `reports/liveness_summary.csv`.

Findings:
- Once a face is detected, recognition is almost perfect (accuracy ≥ 0.96 in every condition for all models). The main loss is **face detection**, which drops to about 0.83 in dim light.
- Logistic Regression ties the cosine baseline and is weaker at "very far" (accuracy 0.958 against 0.988).
- kNN is accurate but unsafe for attendance. Its confidence reflects neighbour agreement, not closeness, so raising `TAU` only cuts false accepts from 18.7% to 8.2%.
- In the attendance demo, all 7 students were marked once, and the unseen stranger went to the review file.

## Limitations

- Only 7 people, one clip each. Frames within a clip are near-duplicates, so scores are optimistic.
- Impostor faces are photos, while enrolled faces are video frames, so the false accept rate is only an estimate.
- Light, distance, and blur are simulated. Real dim, far, and side-angle recordings of consenting people are still needed.
- The threshold was chosen on the same test data.
- Timestamps use the system clock (UTC on the development machine).
- A video replay of the person blinking and turning is the hardest attack. The random challenge order makes it harder, but a long enough recording could pass. We report the measured rate and do not claim it is impossible.
- The glare and moire limits (`GLARE_MAX`, `MOIRE_MAX` in `src/liveness.py`) were set on test images; they need tuning for each webcam and room.
- Live results come from one laptop, one room, and a few people.

## Reproduce the results

Run notebooks 01 to 04 in order. Outputs: `reports/baseline_cosine_results.csv`, `reports/member_B_results.csv`, `reports/attendance_member_B.csv`, `reports/needs_review_member_B.csv`.

For the live liveness test, follow the Windows steps above, then run notebook 05. Outputs: `reports/liveness_trials.csv`, `reports/liveness_summary.csv`, `reports/attendance_live.csv`, `reports/needs_review_live.csv`.
