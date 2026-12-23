#!/usr/bin/env python3
"""
run_handstands.py - every step for the 12 filmed holds.

    python code/run_handstands.py            use the saved landmarks
    python code/run_handstands.py --motion   also measure pixel motion (needs data/*.mov)
    python code/run_handstands.py --pose     track the videos again first (needs data/*.mov)
"""
import glob
import os
import sys

import pandas as pd

import metrics
import score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA, OUT = os.path.join(ROOT, "data"), os.path.join(ROOT, "results")
LM = os.path.join(OUT, "landmarks")


def run(lm_dir, out_dir, max_lean=20.0, trim_s=0.5):
    """Measure every hold from saved landmarks and score the handstands. The two tuck
    planches are measured but not scored: the scale comes from the clips themselves,
    and with two clips one would always get 0 and the other 1."""
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for f in sorted(glob.glob(os.path.join(lm_dir, "*_landmarks.csv*"))):
        planche = "tuckplanche" in f
        s = metrics.analyze(f, out_dir, 2.0 if planche else None, max_lean, trim_s)
        d = pd.read_csv(f)
        h = d[(d.time_s >= s["hold_start_s"] - 0.01) & (d.time_s < s["hold_end_s"])]
        vis = lambda j: round(float(h[[f"left_{j}_vis", f"right_{j}_vis"]].mean().mean()), 2)
        above = h.left_hip_y + h.right_hip_y < h.left_shoulder_y + h.right_shoulder_y
        rows.append({"clip": s["video"], "clip_s": round(float(d.time_s.iloc[-1]), 1),
                     "hold_start_s": s["hold_start_s"], "hold_end_s": s["hold_end_s"],
                     "hold_s": s["hold_duration_s"],
                     "detection_pct": round(100 * float(d.nose_x.notna().mean()), 1),
                     "com_tracked_pct": round(100 * s["com_tracked"], 1),
                     "hips_above_shoulders_pct": round(100 * float(above.mean()), 1),
                     "shoulder_vis": vis("shoulder"), "ankle_vis": vis("ankle")})
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "tracking.csv"), index=False)
    df, ideal = score.build_scores(score.load_trials(
        glob.glob(os.path.join(out_dir, "handstand_*_summary.json"))))
    df.to_csv(os.path.join(out_dir, "scores_handstand.csv"), index=False)
    return df, ideal


def main():
    videos = sorted(glob.glob(os.path.join(DATA, "*.mov")))
    if "--pose" in sys.argv:
        import pose_extract
        for v in videos:
            pose_extract.process_video(v, LM, model="heavy", draw=False)
        metrics.pack(LM)
    df, ideal = run(LM, OUT)
    print("ideal pose", {k: round(v, 1) for k, v in ideal.items()})
    print(df.round(3).to_string(index=False))
    run(LM + "_full", os.path.join(OUT, "full_model"))   # same clips, other tracker model
    if "--pose" in sys.argv or "--motion" in sys.argv:
        import baselines
        t = pd.read_csv(os.path.join(OUT, "tracking.csv")).set_index("clip")
        rows = []
        for v in videos:
            n = os.path.splitext(os.path.basename(v))[0]
            rows.append({"video": n, "b1_motion": baselines.b1_motion(
                v, start_s=t.hold_start_s[n], end_s=t.hold_end_s[n])})
        pd.DataFrame(rows).to_csv(os.path.join(OUT, "b1_motion.csv"), index=False)


if __name__ == "__main__":
    main()
