"""Live face attendance with liveness (anti-photo) check.
  python live_attendance.py enrol NAME     # capture 15 face samples of a person, live
  python live_attendance.py run [--scenario NAME]   # live attendance (NAME labels the test in the trials log)
Keys: q = quit. Run with a normal (non-WSL) Python that has opencv-python, mediapipe==0.10.14, numpy."""
import csv
import sys
import time
from collections import Counter, deque
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from faceutils import FaceEngine
from attendance import AttendanceLog
import liveness as lv

ROOT = Path(__file__).resolve().parents[1]
MODELS, GALLERY = ROOT / "data" / "models", ROOT / "data" / "gallery.npz"
THR, UPDATE_MIN, MAX_GALLERY = 0.363, 0.55, 20      # match threshold / min score to refresh profile / samples kept
GREEN, RED, YELLOW, GREY = (0, 200, 0), (0, 0, 230), (0, 200, 230), (180, 180, 180)


def load_gallery():
    return {k: list(v) for k, v in np.load(GALLERY).items()} if GALLERY.exists() else {}


def save_gallery(g):
    GALLERY.parent.mkdir(parents=True, exist_ok=True)
    np.savez(GALLERY, **{k: np.array(v) for k, v in g.items()})


def identify(emb, gal):
    best, score = "Unknown", -1.0
    for name, embs in gal.items():
        s = float((np.array(embs) @ emb).max())
        if s > score:
            best, score = name, s
    return (best if score >= THR else "Unknown"), score


class Session:
    """Camera-independent state machine: SEARCH -> CHALLENGE -> result message -> SEARCH."""
    def __init__(self, log, on_live=None, trials_path=None, scenario=""):
        self.log, self.on_live, self.trials_path, self.scenario = log, on_live, trials_path, scenario
        self.votes, self.cool, self.unk_until = deque(maxlen=5), {}, 0.0
        self.msg, self.msg_color, self.msg_until = "", GREY, 0.0
        self.last, self.last_seen, self.dbg = {}, 0.0, {}
        self._reset()

    def _reset(self):
        self.state, self.target, self.ch = "SEARCH", None, None
        self.blink, self.glare, self.moire = lv.BlinkDetector(), [], []

    def _stable(self):
        if len(self.votes) < 3:
            return None
        name, c = Counter(self.votes).most_common(1)[0]
        return name if c >= 3 else None

    def _show(self, text, color, now, secs):
        self.msg, self.msg_color, self.msg_until = text, color, now + secs

    def step(self, now, found, ident, mesh, crop):
        """ident=(name, score, emb) or None; mesh=dict(ok, ear, yaw) or None; crop=face image or None."""
        if not found:
            if now - self.last_seen > 1.0:
                self.votes.clear(); self._reset()
            return self._hud(now)
        self.last_seen = now
        if ident:
            self.votes.append(ident[0]); self.last[ident[0]] = (ident[2], ident[1])
        stable = self._stable()
        if now < self.msg_until:
            return self._hud(now)
        if self.state == "SEARCH":
            if stable and stable != "Unknown" and now >= self.cool.get(stable, 0) \
                    and self.log._already_marked(stable, time.strftime("%Y-%m-%d")):
                self.cool[stable] = now + 30                      # no repeat challenge for someone already marked today
                self._show(f"{stable}: already marked today", GREEN, now, 2)
            elif stable and stable != "Unknown" and now >= self.cool.get(stable, 0):
                self.state, self.target = "CHALLENGE", stable
                self.ch, self.blink, self.glare, self.moire = lv.Challenge(now), lv.BlinkDetector(), [], []
            elif stable == "Unknown" and now >= self.unk_until:
                self.log.flag("unknown_face", note="needs teacher verification", now=None)
                self.unk_until = now + 10
                self._show("UNKNOWN face - sent for teacher verification", YELLOW, now, 2)
        else:
            if stable and stable != self.target:
                self._reset(); return self._hud(now)
            res = "running"
            if mesh and mesh.get("ok"):
                self.dbg.update(ear=mesh["ear"], yaw=mesh["yaw"])
                res = self.ch.update(self.blink.update(mesh["ear"]), mesh["yaw"], now)
            if crop is not None and crop.size:
                self.glare.append(lv.glare_ratio(crop)); self.moire.append(lv.moire_score(crop))
                self.dbg.update(glare=float(np.median(self.glare)), moire=float(np.median(self.moire)))
            if res == "passed":
                self._finish(now, spoof=(self.dbg.get("glare", 0) > lv.GLARE_MAX or self.dbg.get("moire", 0) > lv.MOIRE_MAX),
                             why="screen/print artefacts")
            elif res == "failed":
                self._finish(now, spoof=True, why="failed liveness challenge")
        return self._hud(now)

    def _trial(self, name, outcome, reason):
        """One row per liveness attempt -> used by notebook 05 for the pass / spoof-accept table."""
        if not self.trials_path:
            return
        p = Path(self.trials_path); new = not p.exists()
        with open(p, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["time", "scenario", "name", "outcome", "reason"])
            w.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), self.scenario, name, outcome, reason])

    def _finish(self, now, spoof, why):
        name = self.target
        self._trial(name, "fail" if spoof else "pass", why if spoof else "challenge ok")
        if spoof:
            self.log.flag("spoof_suspected", note=f"{name}: {why}")
            self._show(f"WARNING: photo/video of {name} shown - not live", RED, now, 4)
            self.cool[name] = now + 5
        else:
            emb, score = self.last[name]
            r = self.log.mark(name, confidence=round(score, 2), model="live+liveness")
            self._show(f"ATTENDANCE MARKED: {name}" if r == "marked" else f"{name}: already marked today", GREEN, now, 3)
            self.cool[name] = now + 10
            if self.on_live and score >= UPDATE_MIN:
                self.on_live(name, emb)
        self._reset()

    def _hud(self, now):
        if now < self.msg_until:
            return dict(text=self.msg, color=self.msg_color, prompt="", left=0)
        if self.state == "CHALLENGE":
            return dict(text=f"{self.target}: do the challenge", color=YELLOW, prompt=self.ch.prompt,
                        left=self.ch.seconds_left(now))
        return dict(text="Look at the camera", color=GREY, prompt="", left=0)


def _open_cam(i):
    cap = cv2.VideoCapture(i, cv2.CAP_DSHOW) if sys.platform == "win32" else cv2.VideoCapture(i)
    if not cap.isOpened():
        sys.exit("Cannot open camera. Close other apps using it, or try a different index.")
    return cap


def _largest(faces):
    return faces[np.argmax(faces[:, 2] * faces[:, 3])]


def enrol(name, cam=0):
    eng, cap, embs, last = FaceEngine(MODELS), _open_cam(cam), [], 0.0
    while len(embs) < 15:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1); faces = eng.detect(frame); now = time.time()
        if len(faces) and now - last > 0.4:
            embs.append(eng.embed(frame, _largest(faces))); last = now
        cv2.putText(frame, f"Enrolling {name}: {len(embs)}/15 (move head slightly)", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, GREEN, 2)
        cv2.imshow("enrol", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release(); cv2.destroyAllWindows()
    if len(embs) >= 5:
        g = load_gallery(); g[name] = embs; save_gallery(g); print(f"saved {len(embs)} samples for {name}")
    else:
        print("not enough samples, nothing saved")


def run(cam=0, scenario=""):
    gal = load_gallery()
    if not gal:
        sys.exit("No enrolled people. Run: python live_attendance.py enrol NAME")
    eng, tracker, cap = FaceEngine(MODELS), lv.MeshTracker(), _open_cam(cam)
    log = AttendanceLog(ROOT / "reports" / "attendance_live.csv", ROOT / "reports" / "needs_review_live.csv")

    def refresh(name, emb):                       # adaptive profile: only after liveness passed + high score
        gal[name] = (gal[name] + [emb])[-MAX_GALLERY:]; save_gallery(gal)
    sess = Session(log, on_live=refresh, trials_path=ROOT / "reports" / "liveness_trials.csv", scenario=scenario)
    n = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1); n += 1; now = time.time()
        faces = eng.detect(frame); found = len(faces) > 0; ident = crop = box = None
        if found:
            row = _largest(faces); x, y, w, h = [max(0, int(v)) for v in row[:4]]; box = (x, y, w, h)
            crop = frame[y:y + h, x:x + w]
            if n % 3 == 0:
                emb = eng.embed(frame, row); name, score = identify(emb, gal); ident = (name, score, emb)
        hud = sess.step(now, found, ident, tracker.update(frame) if found else None, crop)
        if box:
            cv2.rectangle(frame, (box[0], box[1]), (box[0] + box[2], box[1] + box[3]), hud["color"], 2)
        cv2.putText(frame, hud["text"], (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, hud["color"], 2)
        if hud["prompt"]:
            cv2.putText(frame, f'{hud["prompt"]}  ({hud["left"]:.0f}s)', (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.9, YELLOW, 2)
        d = sess.dbg
        cv2.putText(frame, "ear %.2f yaw %.2f glare %.3f moire %.1f" % (d.get("ear", 0), d.get("yaw", 0), d.get("glare", 0), d.get("moire", 0)),
                    (10, frame.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, GREY, 1)
        cv2.imshow("Live attendance (q to quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release(); cv2.destroyAllWindows()


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["enrol"] and len(a) >= 2:
        enrol(a[1].replace(" ", "_"))
    elif a[:1] == ["run"]:
        run(scenario=a[a.index("--scenario") + 1] if "--scenario" in a else "")
    else:
        print(__doc__)
