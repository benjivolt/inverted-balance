"""Did the phone move during the handstands? Needs the videos in data/.

Follows points on the wall and furniture near the left and right edges of the frame, and
measures how far they shift during the hold with the same formula as the sway. The result
is in torso lengths, so it can be compared with the sway. Saves results/camera_check.csv.
"""
import json
import os
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")


def background_shift(clip, start, end, every=12):
    cap = cv2.VideoCapture(os.path.join(ROOT, "data", clip + ".mov"))
    fps, first, shifts, i = cap.get(cv2.CAP_PROP_FPS), None, [[0, 0]], -1
    while cap.grab():
        i += 1
        if i % every or not start <= i / fps <= end:
            continue
        g = cv2.cvtColor(cv2.resize(cap.retrieve()[1], None, fx=.5, fy=.5), cv2.COLOR_BGR2GRAY)
        h, w = g.shape
        if first is None:
            first, edges = g, np.zeros_like(g)
            edges[:h // 2, :int(w * .2)] = edges[:h // 2, int(w * .85):] = 255
            pts = cv2.goodFeaturesToTrack(g, 120, .01, 8, mask=edges)
            continue
        new, ok, _ = cv2.calcOpticalFlowPyrLK(first, g, pts, None, winSize=(31, 31), maxLevel=3)
        shifts.append(np.median((new - pts)[ok.ravel() == 1].reshape(-1, 2), axis=0) / h)
    cap.release()
    s = np.array(shifts)
    return float(np.sqrt(((s - s.mean(0)) ** 2).sum(1).mean()))


def row(r):
    s = json.load(open(os.path.join(RES, r.clip + "_summary.json")))
    return {"clip": r.clip, "camera_shift": round(background_shift(r.clip, r.hold_start_s, r.hold_end_s) / s["torso_scale"], 5),
            "sway": round(s["sway_rms"], 5)}


if __name__ == "__main__":
    tr = pd.read_csv(os.path.join(RES, "tracking.csv"))
    tr = tr[tr["clip"].str.startswith("handstand")]
    with ThreadPoolExecutor(3) as pool:
        out = pd.DataFrame(pool.map(row, tr.itertuples()))
    out.to_csv(os.path.join(RES, "camera_check.csv"), index=False)
    print(out.to_string(index=False))
