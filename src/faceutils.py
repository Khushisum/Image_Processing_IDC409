"""Shared helpers: YuNet detection + SFace embeddings (OpenCV >= 4.8)."""
import cv2
import numpy as np
from pathlib import Path

IMG_EXT = {".jpg", ".jpeg", ".png"}


def _dim(f):      # low light: darken + sensor-like noise
    out = cv2.convertScaleAbs(f, alpha=0.25, beta=0).astype(np.float32)
    out += np.random.default_rng(0).normal(0, 6, out.shape)
    return np.clip(out, 0, 255).astype(np.uint8)


def _far(f):      # subject far from camera: fewer pixels on the face
    return cv2.resize(f, None, fx=0.3, fy=0.3, interpolation=cv2.INTER_AREA)


def _very_far(f):  # subject very far: face only a few pixels wide
    return cv2.resize(f, None, fx=0.15, fy=0.15, interpolation=cv2.INTER_AREA)


def _blur(f):     # motion / focus blur
    return cv2.GaussianBlur(f, (9, 9), 0)


SIM_CONDITIONS = {"dim": _dim, "far": _far, "very_far": _very_far, "blur": _blur}


class FaceEngine:
    def __init__(self, models_dir, score_threshold=0.8):
        models_dir = Path(models_dir)
        self.det = cv2.FaceDetectorYN.create(str(models_dir / "yunet.onnx"), "", (320, 320),
                                             score_threshold=score_threshold, nms_threshold=0.3)
        self.rec = cv2.FaceRecognizerSF.create(str(models_dir / "sface.onnx"), "")

    def detect(self, img):
        h, w = img.shape[:2]
        self.det.setInputSize((w, h))
        _, f = self.det.detect(img)
        return f if f is not None else np.empty((0, 15))

    def embed(self, img, row):
        f = self.rec.feature(self.rec.alignCrop(img, row)).flatten()
        return f / np.linalg.norm(f)

    def analyse(self, img):
        """Largest face -> dict(emb, n_faces, yaw, face_w) or None.
        yaw is a head-turn proxy: horizontal nose offset from the eye midpoint / eye distance (0 = frontal)."""
        f = self.detect(img)
        if len(f) == 0:
            return None
        b = f[np.argmax(f[:, 2] * f[:, 3])]
        re, le, nose = b[4:6], b[6:8], b[8:10]
        yaw = float((nose[0] - (re[0] + le[0]) / 2) / max(abs(le[0] - re[0]), 1e-6))
        return dict(emb=self.embed(img, b), n_faces=len(f), yaw=yaw, face_w=int(b[2]))

    def embedding(self, img):
        """Embedding of the largest face, or (None, 0 faces)."""
        f = self.detect(img)
        if len(f) == 0:
            return None, 0
        b = f[np.argmax(f[:, 2] * f[:, 3])]
        return self.embed(img, b), len(f)

    def embed_folder(self, folder):
        """folder/<person>/*.jpg -> (E, persons, paths). Skips images with no face."""
        E, who, paths = [], [], []
        for p in sorted(Path(folder).rglob("*")):
            if p.suffix.lower() not in IMG_EXT:
                continue
            img = cv2.imread(str(p))
            if img is None:
                continue
            e, _ = self.embedding(img)
            if e is not None:
                E.append(e); who.append(p.parent.name); paths.append(str(p))
        return np.array(E), np.array(who), paths

    def process_video(self, path, step=5, conditions=None, person=None, source="baseline", max_side=960):
        """Read the video once; for each condition {name: transform or None} analyse every `step`-th frame."""
        conditions = conditions or {"normal": None}
        person = person or Path(path).stem
        cap = cv2.VideoCapture(str(path))
        recs, i = [], 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if i % step == 0:
                if max(frame.shape[:2]) > max_side:
                    s = max_side / max(frame.shape[:2])
                    frame = cv2.resize(frame, None, fx=s, fy=s)
                for cname, fn in conditions.items():
                    img = fn(frame) if fn else frame
                    a = self.analyse(img)
                    recs.append(dict(person=person, condition=cname, source=source, frame=i,
                                     detected=a is not None, n_faces=a["n_faces"] if a else 0,
                                     emb=a["emb"] if a else None,
                                     yaw=a["yaw"] if a else float("nan"),
                                     face_w=a["face_w"] if a else 0))
            i += 1
        cap.release()
        return recs


def _side_light(bright_side):
    """Light from one side only (like Yale's left-light / right-light images)."""
    def fn(f):
        w = f.shape[1]
        ramp = np.linspace(1.0, 0.15, w, dtype=np.float32)   # bright left -> dark right
        if bright_side == "right":
            ramp = ramp[::-1]
        return np.clip(f.astype(np.float32) * ramp[None, :, None], 0, 255).astype(np.uint8)
    return fn


SIM_CONDITIONS.update({"left_lit": _side_light("left"), "right_lit": _side_light("right")})
