#!/usr/bin/env python3
"""
run_yoga.py - the same measurements on yoga videos of another person.

Dataset: "Yoga for All" (Kanorewala et al., 2023), CC BY 4.0,
doi:10.17632/jc4mmnvcdk.1. One person does each pose correctly in four clips and
incorrectly in four clips, filmed from different sides.

The clips also show the person getting ready, so the start and end of every pose were
marked by eye, before any score was calculated. They are in data/yoga_pose_times.csv.

    python code/run_yoga.py                      use the saved landmarks
    python code/run_yoga.py --motion VIDEO_DIR   also measure pixel motion
    python code/run_yoga.py --pose VIDEO_DIR     track the videos again first
Videos must be named like Tadasana_right_a1.mp4 (right or wrong, clip 1 to 4).
"""
import os
import sys
from multiprocessing import Pool

import pandas as pd

import metrics

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "yoga")
LM = os.path.join(OUT, "landmarks")
KEEP = ["nose"] + [f"{s}_{j}" for s in ("left", "right") for j in ("shoulder", "elbow", "wrist", "hip")]


def pose(video):
    import pose_extract
    pose_extract.process_video(video, LM, model="heavy", draw=False)


def motion(job):
    import baselines
    return baselines.b1_motion(job[0], start_s=job[1], end_s=job[2])


def run(out_dir, steadiest=None):
    """Measure every pose. steadiest=4 uses only the steadiest 4 seconds of it."""
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for c in pd.read_csv(os.path.join(ROOT, "data", "yoga_pose_times.csv")).itertuples():
        f = os.path.join(LM, c.clip + "_landmarks.csv.gz")
        s = metrics.analyze(f, out_dir, steadiest, between=(c.start_s, c.end_s))
        d = pd.read_csv(f)
        rows.append({"clip": c.clip, "view": c.view, "hold_start_s": s["hold_start_s"],
                     "hold_end_s": s["hold_end_s"], "hold_s": s["hold_duration_s"],
                     "detection_pct": round(100 * float(d.nose_x.notna().mean()), 1),
                     "com_tracked_pct": round(100 * s["com_tracked"], 1),
                     "elbow_sd": round(s["elbow_std_deg"], 2), "shoulder_sd": round(s["shoulder_std_deg"], 2)})
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(out_dir, "tracking.csv"), index=False)
    return t


def main():
    videos = sys.argv[2] if len(sys.argv) > 2 else None
    clips = pd.read_csv(os.path.join(ROOT, "data", "yoga_pose_times.csv")).clip
    if "--pose" in sys.argv:
        os.makedirs(LM, exist_ok=True)
        with Pool(4) as p:
            p.map(pose, [os.path.join(videos, c + ".mp4") for c in clips], chunksize=1)
        metrics.pack(LM, KEEP)
    t = run(OUT)
    if videos:
        with Pool(4) as p:
            t["b1_motion"] = p.map(motion, [(os.path.join(videos, r.clip + ".mp4"), r.hold_start_s, r.hold_end_s)
                                            for r in t.itertuples()], chunksize=1)
        t[["clip", "b1_motion"]].to_csv(os.path.join(OUT, "b1_motion.csv"), index=False)


if __name__ == "__main__":
    main()
