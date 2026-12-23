#!/usr/bin/env python3
"""
final_stats.py - every handstand number in the paper, saved to results/paper_stats.json.

    python code/final_stats.py      (run code/run_handstands.py first)
"""
import contextlib
import glob
import io
import json
import os
import tempfile

import pandas as pd
from scipy.stats import spearmanr

import run_handstands
import score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")


def rho(a, b):
    """Spearman correlation of two columns indexed by clip."""
    return round(float(spearmanr(a, b.reindex(a.index)).statistic), 2)


def hqs(folder):
    return pd.read_csv(os.path.join(folder, "scores_handstand.csv")).set_index("trial").HQS_full_B3


def summaries(folder, kind):
    return pd.DataFrame([json.load(open(p)) for p in sorted(
        glob.glob(os.path.join(folder, kind + "_*_summary.json")))]).set_index("video")


def rescored(lm, **settings):
    """The ranking when the hold is cut in a different way."""
    with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
        run_handstands.run(lm, tmp, **settings)
        return hqs(tmp)


def leg_effect(h):
    """Sway when the legs may join the center of mass, next to the sway we report."""
    import figures
    import metrics
    out = {}
    for n in h.index:
        d = metrics.load_and_clean(os.path.join(RES, "landmarks", n + "_landmarks.csv.gz"))
        m = pd.read_csv(os.path.join(RES, n + "_metrics.csv"))
        keep = d.time_s.between(m.time_s.iloc[0], m.time_s.iloc[-1]).to_numpy()
        loose = metrics.sway_metrics(figures.legs_when_visible(d)[keep], h.torso_scale[n])["sway_rms"]
        out[n] = [round(h.sway_rms[n], 3), round(loose, 3), round(loose / h.sway_rms[n], 1)]
    return out


def no_shape_fix(h):
    """The mean angles if the tall frame is treated like a square one."""
    import metrics
    rows = []
    for n in h.index:
        d = metrics.load_and_clean(os.path.join(RES, "landmarks", n + "_landmarks.csv.gz"))
        x = [c for c in d if c.endswith("_x")]
        d[x] = d[x] * d.height.iloc[0] / d.width.iloc[0]
        m = pd.read_csv(os.path.join(RES, n + "_metrics.csv"))
        a = metrics.compute_angles(d)
        rows.append(a[a.frame.isin(m.frame)][["elbow_deg", "shoulder_deg", "body_lean_deg"]].mean())
    return pd.DataFrame(rows).mean().round(1).to_dict()


def main():
    full = os.path.join(RES, "full_model")
    h, hf = summaries(RES, "handstand"), summaries(full, "handstand")
    p, pf = summaries(RES, "tuckplanche"), summaries(full, "tuckplanche")
    sc = pd.read_csv(os.path.join(RES, "scores_handstand.csv")).set_index("trial")
    tr = pd.read_csv(os.path.join(RES, "tracking.csv")).set_index("clip")
    b1 = -pd.read_csv(os.path.join(RES, "b1_motion.csv")).set_index("video").b1_motion
    trials = score.load_trials(glob.glob(os.path.join(RES, "handstand_*_summary.json")))
    q, lm = sc.HQS_full_B3, os.path.join(RES, "landmarks")
    weights = {}
    for name, w in {"sway": (.5, .25, .25), "shape": (.25, .5, .25), "fatigue": (.25, .25, .5)}.items():
        weights[name] = rho(q, score.build_scores(trials, w)[0].set_index("trial").HQS_full_B3)
    parts = {}
    for name, w in {"no sway": (0, .5, .5), "no shape": (.5, 0, .5), "no fatigue": (.5, .5, 0)}.items():
        parts[name] = rho(q, score.build_scores(trials, w)[0].set_index("trial").HQS_full_B3)
    hs = tr.loc[h.index]
    r = lambda v, n=1: round(float(v), n)
    out = {
        "handstands": len(h), "planches": len(p),
        "clip_s": [r(hs.clip_s.min()), r(hs.clip_s.max())],
        "hold_s": {"mean": r(hs.hold_s.mean()), "min": r(hs.hold_s.min()), "max": r(hs.hold_s.max())},
        "detection_pct_min": r(tr.detection_pct.min()), "com_tracked_pct_min": r(hs.com_tracked_pct.min()),
        "shoulder_vis": r(hs.shoulder_vis.mean(), 2), "ankle_vis": r(hs.ankle_vis.mean(), 2),
        "ideal_pose": {k: r(v) for k, v in score.compute_ideal_pose(trials).items()},
        "elbow": {"mean": r(h.elbow_mean_deg.mean()), "spread": r(h.elbow_std_deg.mean())},
        "shoulder": {"mean": r(h.shoulder_mean_deg.mean()), "spread": r(h.shoulder_std_deg.mean())},
        "body_line_mean": r(h.body_lean_mean_deg.mean()),
        "hqs": {"mean": r(q.mean()), "sd": r(q.std()), "best": q.idxmax(), "max": r(q.max()),
                "worst": q.idxmin(), "min": r(q.min())},
        "sway_rms": {k: r(v, 3) for k, v in h.sway_rms.items()},
        "fatigue_ratio": {"mean": r(h.fatigue_sway_ratio.mean(), 2), "median": r(h.fatigue_sway_ratio.median(), 2),
                          "above_1": int((h.fatigue_sway_ratio > 1).sum()),
                          **{k: r(v, 2) for k, v in h.fatigue_sway_ratio.items()}},
        "rank_match": {"motion_vs_score": rho(q, b1), "shape_vs_score": rho(q, sc.angle_only_B2),
                       "motion_vs_shape": rho(sc.angle_only_B2, b1)},
        "other_weights": weights, "one_part_removed": parts,
        "other_hold_rules": {f"{a:g} degrees, {t:g} s cut": rho(q, rescored(lm, max_lean=a, trim_s=t))
                             for a in (15, 20, 25) for t in (0, .5, 1) if (a, t) != (20, .5)},
        "other_model": {"rank_match": rho(q, hqs(full)),
                        "hqs": {k: [r(v), r(hqs(full)[k])] for k, v in q.items()},
                        "elbow_gap": r((h.elbow_mean_deg - hf.elbow_mean_deg).abs().mean()),
                        "shoulder_gap": r((h.shoulder_mean_deg - hf.shoulder_mean_deg).abs().mean()),
                        "body_line_gap": r((h.body_lean_mean_deg - hf.body_lean_mean_deg).abs().mean()),
                        "sway_rank": rho(h.sway_rms, hf.sway_rms),
                        "fatigue_rank": rho(h.fatigue_sway_ratio, hf.fatigue_sway_ratio)},
        "angles_without_frame_shape_fix": no_shape_fix(h),
        "sway_without_and_with_legs": leg_effect(h),
        "hold_length_vs_score": rho(q, h.hold_duration_s),
        "planche": {k: {"sway_rms": [r(p.sway_rms[k], 3), r(pf.sway_rms[k], 3)],
                        "elbow": [r(p.elbow_mean_deg[k]), r(pf.elbow_mean_deg[k])],
                        "shoulder": [r(p.shoulder_mean_deg[k]), r(pf.shoulder_mean_deg[k])]} for k in p.index},
    }
    with open(os.path.join(RES, "paper_stats.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
