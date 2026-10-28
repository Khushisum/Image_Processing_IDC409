"""Builds the shared experiment data (enrol/test split + impostor pools). Public datasets only."""
import numpy as np
import pandas as pd
from pathlib import Path
from faceutils import SIM_CONDITIONS

VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


def build_experiment(eng, root, step=5, enrol_frac=0.3, seed=0):
    root = Path(root)
    vid_dir, face_dir = root / "data" / "test_videos", root / "data" / "test_faces"

    # 1. video frames -> embeddings under the normal condition and every simulated condition
    recs = []
    vids = [p for p in sorted(vid_dir.glob("*")) if p.suffix.lower() in VIDEO_EXT]
    assert vids, "No videos in data/test_videos/ (download free clips from Mixkit first)"
    for v in vids:
        recs += eng.process_video(v, step, {"normal": None, **SIM_CONDITIONS}, person=v.stem)
    frames = pd.DataFrame(recs)

    # 2. enrol each person from the first part of their clip; the rest of the clip is test data
    enrol, cut = {}, {}
    for p in sorted(frames.person.unique()):
        d = frames[(frames.person == p) & (frames.condition == "normal") & frames.detected].sort_values("frame")
        if len(d) < 6:
            print("skipping", p, "(too few detected frames)")
            continue
        k = max(3, int(enrol_frac * len(d)))
        enrol[p] = np.stack(d.emb.values[:k])
        cut[p] = d.frame.values[k - 1]
    people = np.array(sorted(enrol))
    assert len(people) >= 2, "Need at least 2 usable clips of different people"
    frames = frames[frames.person.isin(people)].copy()
    test = frames[[r.frame > cut[r.person] for r in frames.itertuples()]].copy()

    # 3. impostors (LFW / Wikimedia people), split BY PERSON so unseen test faces stay unseen
    E_imp, who_imp, _ = eng.embed_folder(face_dir)
    keep = ~np.isin(who_imp, people)
    E_imp, who_imp = E_imp[keep], who_imp[keep]
    imp_people = np.unique(who_imp)
    assert len(imp_people) >= 2, "Need impostor photos of >= 2 people in data/test_faces/ (run notebook 01)"
    rng = np.random.default_rng(seed)
    rng.shuffle(imp_people)
    half = len(imp_people) // 2
    tr, te = np.isin(who_imp, imp_people[:half]), np.isin(who_imp, imp_people[half:])
    return dict(people=people, enrol=enrol, test=test,
                E_unk_tr=E_imp[tr], E_unk_te=E_imp[te], who_unk_te=who_imp[te])
