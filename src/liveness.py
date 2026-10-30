"""Liveness checks: random blink / head-turn challenge + screen/print artefact checks.
Needs: opencv-python, numpy, mediapipe (only for MeshTracker)."""
import random
from collections import deque
import cv2
import numpy as np

TURN_THR = 0.30        # head-turn size needed (0 = frontal). Lower = easier
STEP_SECONDS = 6.0     # time allowed per challenge step
GLARE_MAX = 0.08       # share of saturated pixels in face crop above which it looks like glare
MOIRE_MAX = 35.0       # FFT peak ratio above which it looks like a screen pixel grid

L_EYE = [33, 160, 158, 133, 153, 144]
R_EYE = [362, 385, 387, 263, 373, 380]


def _d(a, b):
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def eye_ratio(p, idx):
    a = [p[i] for i in idx]
    return (_d(a[1], a[5]) + _d(a[2], a[4])) / (2 * _d(a[0], a[3]) + 1e-6)


class MeshTracker:
    """MediaPipe face mesh -> eye openness (ear) and head turn (yaw; + = nose towards screen right)."""
    def __init__(self):
        import mediapipe as mp
        self.m = mp.solutions.face_mesh.FaceMesh(max_num_faces=1, min_detection_confidence=0.5,
                                                 min_tracking_confidence=0.5)

    def update(self, bgr):
        h, w = bgr.shape[:2]
        r = self.m.process(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        if not r.multi_face_landmarks:
            return dict(ok=False)
        p = [(l.x * w, l.y * h) for l in r.multi_face_landmarks[0].landmark]
        ear = (eye_ratio(p, L_EYE) + eye_ratio(p, R_EYE)) / 2
        half = abs(p[454][0] - p[234][0]) / 2 + 1e-6
        yaw = (p[1][0] - (p[234][0] + p[454][0]) / 2) / half
        return dict(ok=True, ear=float(ear), yaw=float(yaw))


class BlinkDetector:
    """Counts blinks: eye ratio drops below 75% of this person's open-eye level, then recovers."""
    def __init__(self):
        self.hist, self.closed, self.count = deque(maxlen=90), False, 0

    def update(self, ear):
        self.hist.append(ear)
        if len(self.hist) < 15:
            return self.count
        thr = 0.75 * float(np.percentile(self.hist, 90))
        if ear < thr and not self.closed:
            self.closed = True
        elif ear >= thr * 1.05 and self.closed:
            self.closed = False
            self.count += 1
        return self.count


class Challenge:
    """Two random steps: 'BLINK TWICE' + one head turn (left or right), in random order."""
    def __init__(self, now):
        steps = ["BLINK TWICE", random.choice(["TURN HEAD RIGHT", "TURN HEAD LEFT"])]
        random.shuffle(steps)
        self.steps, self.i, self.t0, self.base, self.hold = steps, 0, now, 0, 0

    @property
    def prompt(self):
        return self.steps[self.i]

    def seconds_left(self, now):
        return max(0.0, STEP_SECONDS - (now - self.t0))

    def update(self, blinks, yaw, now):
        if now - self.t0 > STEP_SECONDS:
            return "failed"
        s, ok = self.steps[self.i], False
        if s == "BLINK TWICE":
            ok = blinks - self.base >= 2
        else:
            want = 1 if "RIGHT" in s else -1
            self.hold = self.hold + 1 if yaw * want > TURN_THR else 0
            ok = self.hold >= 3
        if ok:
            self.i += 1
            self.t0, self.base, self.hold = now, blinks, 0
            if self.i == len(self.steps):
                return "passed"
        return "running"


def glare_ratio(crop):
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    return float((g >= 245).mean())


def moire_score(crop):
    """Peak-to-mean ratio of high-frequency energy; screens show strong periodic peaks (moire)."""
    g = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), (128, 128)).astype(np.float32)
    g = (g - g.mean()) * np.outer(np.hanning(128), np.hanning(128))
    F = np.abs(np.fft.fftshift(np.fft.fft2(g)))
    yy, xx = np.indices(F.shape)
    r = np.hypot(yy - 64, xx - 64)
    band = F[(r > 20) & (r < 60)]
    return float(band.max() / (band.mean() + 1e-6))
