#!/usr/bin/env python3
"""
yoga_eval.py - does the score put correct yoga holds above incorrect ones?

Each pose is scored as its own group, with its own ideal pose and its own scale, the
same way the handstands are. Results go to results/yoga/yoga_results.json.

    python code/yoga_eval.py      (run code/run_yoga.py first)
"""
import contextlib
import glob
import io
import json
import os
import tempfile

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

import metrics
import run_yoga
import score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "yoga")
LYING = "Bhujangasana"      # done on the floor, so it is only used in a side check


def auc(s, y):
    """Chance that a random correct clip scores above a random incorrect clip."""
    s, y = np.asarray(s, float), np.asarray(y)
    d = s[y == 1][:, None] - s[y == 0][None, :]
    return float(np.mean((d > 0) + 0.5 * (d == 0)))


def interval(draw, n=5000, seed=0):
    rng = np.random.RandomState(seed)
    v = [draw(rng) for _ in range(n)]
    return [round(float(np.nanpercentile(v, q)), 2) for q in (2.5, 97.5)]


def scored(folder, keep=lambda clip: True, tracked=0.5):
    """Score every pose as its own group. y is 1 for a correct clip. A clip is only used
    if its center of mass was tracked for more than this share of the hold."""
    rows = []
    files = [f for f in sorted(glob.glob(os.path.join(folder, "*_summary.json")))
             if keep(os.path.basename(f).replace("_summary.json", ""))]
    trials = [t for t in score.load_trials(files) if t["summary"]["com_tracked"] > tracked]
    for pose in sorted({t["name"].split("_")[0] for t in trials}):
        df, _ = score.build_scores([t for t in trials if t["name"].startswith(pose)])
        rows.append(df.assign(pose=pose, y=df.trial.str.contains("right").astype(int)))
    return pd.concat(rows, ignore_index=True)


def missed_pose(slack=1.5):
    """In how many clips is the steadiest 4 seconds of the whole video outside the pose?"""
    n = 0
    with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
        for c in pd.read_csv(os.path.join(ROOT, "data", "yoga_pose_times.csv")).itertuples():
            if not c.clip.startswith(LYING):
                s = metrics.analyze(os.path.join(run_yoga.LM, c.clip + "_landmarks.csv.gz"), tmp, 4.0)
                n += not c.start_s - slack <= s["hold_start_s"] + 2 <= c.end_s + slack
    return n


def main():
    every = scored(OUT)
    Q = every[every.pose != LYING].reset_index(drop=True)
    Q = Q.merge(pd.read_csv(os.path.join(OUT, "b1_motion.csv")), left_on="trial", right_on="clip").drop(columns="clip")
    Q.round(4).to_csv(os.path.join(OUT, "scores.csv"), index=False)
    S, y, hqs = Q[["S_norm", "C_norm", "F_norm"]].to_numpy(), Q.y.to_numpy(), Q.HQS_full_B3.to_numpy()
    per = [{"pose": p, "correct": round(float(g[g.y == 1].HQS_full_B3.mean()), 1),
            "incorrect": round(float(g[g.y == 0].HQS_full_B3.mean()), 1),
            "auc": round(auc(g.HQS_full_B3, g.y), 2)} for p, g in Q.groupby("pose")]
    gaps = np.array([p["correct"] - p["incorrect"] for p in per])

    # Interval 1 redraws clips. Interval 2 redraws whole poses, since clips of the same
    # pose are alike.
    def by_clip(r):
        i = r.randint(0, len(y), len(y))
        return auc(hqs[i], y[i]) if 0 < y[i].sum() < len(y) else np.nan

    idx = [np.where(Q.pose == p)[0] for p in sorted(Q.pose.unique())]

    def by_pose(r):
        i = np.concatenate([idx[k] for k in r.randint(0, len(idx), len(idx))])
        return auc(hqs[i], y[i])

    grid = [(a / 20, b / 20, (20 - a - b) / 20) for a in range(21) for b in range(21 - a)]
    g_auc = np.array([auc(S @ np.array(w), y) for w in grid])
    z = lambda c: Q.groupby("pose")[c].transform(lambda v: (v - v.mean()) / v.std())
    tr = pd.read_csv(os.path.join(OUT, "tracking.csv")).set_index("clip")
    used, side = tr.loc[Q.trial], tr.index[tr.view == "side"]
    sq = scored(OUT, lambda c: c in side and not c.startswith(LYING))
    def with_cutoff(share):
        q = scored(OUT, lambda c: not c.startswith(LYING), share)
        return len(q), round(auc(q.HQS_full_B3, q.y), 2)

    cutoffs = [with_cutoff(t)[1] for t in (0.25, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99)]
    with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
        run_yoga.run(tmp, steadiest=4.0)
        four = scored(tmp, lambda c: not c.startswith(LYING))
    out = {
        "clips": len(Q), "clips_marked": int((~tr.index.str.startswith(LYING)).sum()),
        "correct_clips": int(y.sum()),
        "not_tracked": sorted(set(tr.index[~tr.index.str.startswith(LYING)]) - set(Q.trial)),
        "poses": len(per), "steadiest_4s_outside_pose": missed_pose(),
        "clips_any_tracking": with_cutoff(0)[0], "auc_any_tracking": with_cutoff(0)[1],
        "auc_cutoff_25_to_99_pct": [min(cutoffs), max(cutoffs)],
        "per_pose": per, "mean_gap": round(float(gaps.mean()), 1),
        "poses_correct_higher": int((gaps > 0).sum()), "wilcoxon_p_by_pose": round(float(wilcoxon(gaps).pvalue), 3),
        "auc": round(auc(hqs, y), 2),
        "auc_interval_by_clip": interval(by_clip), "auc_interval_by_pose": interval(by_pose),
        "auc_parts": {k: round(auc(S[:, i], y), 2) for i, k in enumerate(("sway", "form", "fatigue"))},
        "auc_motion_only": round(auc(-z("b1_motion"), y), 2),
        "auc_side_views": round(auc(sq.HQS_full_B3, sq.y), 2), "side_clips": len(sq),
        "auc_steadiest_4s": round(auc(four.HQS_full_B3, four.y), 2),
        "auc_with_lying_pose": round(auc(every.HQS_full_B3, every.y), 2),
        "best_weights": grid[int(g_auc.argmax())], "auc_all_weights": [round(float(g_auc.min()), 2), round(float(g_auc.max()), 2)],
        "motion_vs_form": round(float(spearmanr(-z("b1_motion"), z("C_norm")).statistic), 2),
        "hold_s": [round(float(v), 1) for v in (used.hold_s.min(), used.hold_s.mean(), used.hold_s.max())],
        "detection_pct_mean": round(float(used.detection_pct.mean()), 1),
        "com_tracked_pct": [round(float(used.com_tracked_pct.min()), 1), round(float(used.com_tracked_pct.mean()), 1)],
        "median_elbow_sd": round(float(used.elbow_sd.median()), 1),
        "median_shoulder_sd": round(float(used.shoulder_sd.median()), 1),
    }
    with open(os.path.join(OUT, "yoga_results.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
