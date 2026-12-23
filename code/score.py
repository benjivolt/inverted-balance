#!/usr/bin/env python3
"""
score.py - step 5: the Hold Quality Score (HQS).

Every hold has three numbers where lower is better: sway, form error, fatigue ratio.
Each one is scaled inside the group, so the best hold gets 1 and the worst gets 0.
HQS = 100 * (a weighted average of the three), with equal weights.

The ideal pose is the mean of the angles in the steadiest 5% of frames of each hold.
"""
import json
import os

import numpy as np
import pandas as pd

# Knees and hips are not used, because the knees and feet leave the frame.
ANGLE_COLS = ["elbow_deg", "shoulder_deg", "body_lean_deg"]
STABLE_FRAC = 0.05   # top 5% most-stable frames define the ideal pose


def load_trials(summary_paths):
    trials = []
    for sp in sorted(summary_paths):
        with open(sp) as f:
            summary = json.load(f)
        mpath = sp.replace("_summary.json", "_metrics.csv")
        mdf = pd.read_csv(mpath) if os.path.exists(mpath) else None
        trials.append({"name": summary.get("video", os.path.basename(sp)),
                       "summary": summary, "metrics": mdf})
    return trials


def _com_speed(mdf, scale):
    com = mdf[["com_x", "com_y"]].to_numpy(float) / (scale + 1e-9)
    sp = np.linalg.norm(np.diff(com, axis=0), axis=1)
    return np.concatenate([[sp[0] if len(sp) else 0.0], sp])  # align length


def compute_ideal_pose(trials):
    """Mean joint-angle vector of the most-stable (low-COM-speed) frames."""
    rows = []
    for t in trials:
        mdf, summ = t["metrics"], t["summary"]
        if mdf is None or not len(mdf):
            continue
        scale = summ.get("torso_scale", 1.0) or 1.0
        spd = _com_speed(mdf, scale)
        k = max(int(len(mdf) * STABLE_FRAC), 1)
        idx = np.argsort(spd)[:k]
        rows.append(mdf.iloc[idx][ANGLE_COLS].to_numpy(float))
    if not rows:
        return {c: np.nan for c in ANGLE_COLS}
    pooled = np.vstack(rows)
    return {c: float(np.nanmean(pooled[:, i])) for i, c in enumerate(ANGLE_COLS)}


def correctness_deviation(mdf, ideal):
    """Mean RMS deviation (deg) of frame joint angles from the ideal pose."""
    if mdf is None or not len(mdf):
        return np.nan
    ideal_vec = np.array([ideal[c] for c in ANGLE_COLS])
    ang = mdf[ANGLE_COLS].to_numpy(float)
    dev = np.sqrt(np.nanmean((ang - ideal_vec) ** 2, axis=1))
    return float(np.nanmean(dev))


def _minmax_invert(raw):
    """Map raw values to [0,1] where LOWER raw -> HIGHER score."""
    raw = np.asarray(raw, float)
    lo, hi = np.nanmin(raw), np.nanmax(raw)
    if hi - lo < 1e-12:
        return np.full_like(raw, 0.5)
    return 1.0 - (raw - lo) / (hi - lo)


def build_scores(trials, weights=(1 / 3, 1 / 3, 1 / 3), stability_key="sway_rms",
                 fatigue_key="fatigue_sway_ratio"):
    ideal = compute_ideal_pose(trials)
    names = [t["name"] for t in trials]
    stab_raw = [t["summary"].get(stability_key, np.nan) for t in trials]
    fat_raw = [t["summary"].get(fatigue_key, np.nan) for t in trials]
    corr_raw = [correctness_deviation(t["metrics"], ideal) for t in trials]

    S = _minmax_invert(stab_raw)
    C = _minmax_invert(corr_raw)
    F = _minmax_invert(fat_raw)
    ws, wc, wf = weights
    hqs = 100.0 * (ws * S + wc * C + wf * F)

    df = pd.DataFrame({
        "trial": names,
        "stability_raw": stab_raw, "correctness_raw_deg": corr_raw, "fatigue_raw": fat_raw,
        "S_norm": S, "C_norm": C, "F_norm": F,
        "HQS_full_B3": hqs,
        "angle_only_B2": 100.0 * C,   # baseline B2: correctness only
    })
    return df.sort_values("HQS_full_B3", ascending=False).reset_index(drop=True), ideal
