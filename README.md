# Image_Processing_IDC409: Face-Recognition Attendance Prototype

Recognise known faces in classroom images or video and write attendance (name, date, time) to a CSV file.
Course project for IDC409, Project 7 (Image Processing).

**Team:** [Member A], [Member B], [Member C]

## How it works

frame → face detection (OpenCV YuNet) → pretrained CNN embedding (OpenCV SFace, 128 numbers) → classifier → known student or **Unknown** → attendance CSV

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

## Notebooks (run in this order)

1. `01_detection_embedding.ipynb`: downloads the pretrained models and extracts face embeddings.
2. `02_licensed_data_video_recognition.ipynb`: logs data provenance, processes video frames, and gives a first FAR/FRR test.
3. `03_shared_baseline_conditions.ipynb`: the shared data split and the training-free cosine-similarity baseline, tested under light, distance and angle.
4. `04_member_B_knn_logreg.ipynb`: kNN and Logistic Regression compared with the baseline, the unknown-face extension, and the attendance CSV demo.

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
