#!/usr/bin/env python3
"""
metrics.py - steps 2 to 4: shape, sway, and the start and end of the hold.

Turns a landmarks CSV (from pose_extract.py) into biomechanical metrics:
  step 2: elbow angle, shoulder angle, body line
  step 3: center of mass and sway
  step 4: find the hold, then compare its first and last 25%

Design notes
------------
* MediaPipe gives x as a share of the frame width and y as a share of the frame
  height. Those are different lengths unless the video is square, so x is
  multiplied by width / height before any angle or distance is measured.
* For each joint we compute both sides and keep the side the camera sees better.
* COM is the center of mass of the head, trunk and arms, with Winter's segment
  masses. The legs are left out because the knees and feet leave the frame: a body
  part that comes and goes would make the COM jump even when the athlete is still.
* Sway is divided by torso length, so camera distance does not matter.

CLI:
  python code/metrics.py results/handstand_test_landmarks.csv
"""
import glob
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", message="Mean of empty slice")
warnings.filterwarnings("ignore", message="Degrees of freedom <= 0")

# 33 BlazePose landmark names (must match pose_extract.py column prefixes).
LANDMARK_NAMES = [
    "nose", "left_eye_inner", "left_eye", "left_eye_outer", "right_eye_inner",
    "right_eye", "right_eye_outer", "left_ear", "right_ear", "mouth_left",
    "mouth_right", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_pinky", "right_pinky", "left_index",
    "right_index", "left_thumb", "right_thumb", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle", "left_heel",
    "right_heel", "left_foot_index", "right_foot_index",
]

# Joint angle = angle at the middle landmark of each triplet.
ANGLE_DEFS = {
    "elbow": ("shoulder", "elbow", "wrist"),     # arm straightness
    "shoulder": ("hip", "shoulder", "elbow"),    # shoulder flexion (open/closed)
}
ANGLE_KEYS = list(ANGLE_DEFS.keys())

# Winter segment masses: (landmarks whose midpoint stands for the segment, share of
# body mass). "S" is the camera side. Arms count for both sides, since the two sides
# line up in a side view. The legs (32.2%) are left out.
SEGMENTS = [
    (["nose"], 0.081),                     # head and neck
    (["S_shoulder", "S_hip"], 0.497),      # trunk
    (["S_shoulder", "S_elbow"], 0.056),    # upper arms
    (["S_elbow", "S_wrist"], 0.032),       # forearms
    (["S_wrist"], 0.012),                  # hands
]

VIS_THRESH = 0.3   # below this, a landmark is treated as missing


# ----------------------------- helpers ------------------------------------
def load_and_clean(csv_path):
    """Load landmarks CSV; mask low-visibility points to NaN; interpolate gaps."""
    df = pd.read_csv(csv_path)
    df = df[df["nose_x"].notna()].reset_index(drop=True)      # frames with a pose
    for name in LANDMARK_NAMES:
        vcol = f"{name}_vis"
        if vcol in df:
            bad = df[vcol] < VIS_THRESH
            for c in (f"{name}_x", f"{name}_y", f"{name}_z"):
                if c in df:
                    df.loc[bad, c] = np.nan
    if "width" not in df:
        sys.exit(f"{csv_path} has no frame size. Run pose_extract.py again.")
    aspect = df["width"].iloc[0] / df["height"].iloc[0]
    x_cols = [f"{name}_x" for name in LANDMARK_NAMES if f"{name}_x" in df]
    df[x_cols] = df[x_cols] * aspect        # now x and y use the same unit
    coord_cols = [c for c in df.columns if c.endswith(("_x", "_y", "_z"))]
    df[coord_cols] = df[coord_cols].interpolate(limit=5, limit_direction="both")
    return df


def _xy(df, name):
    return df[[f"{name}_x", f"{name}_y"]].to_numpy(dtype=float)


def _vis_mean(df, names):
    cols = [f"{n}_vis" for n in names if f"{n}_vis" in df]
    return float(np.nanmean(df[cols].to_numpy(dtype=float))) if cols else 0.0


def _angle(a, b, c):
    """Angle (deg) at b for triplet a-b-c; a,b,c are Nx2 arrays."""
    ba, bc = a - b, c - b
    nba = np.linalg.norm(ba, axis=1)
    nbc = np.linalg.norm(bc, axis=1)
    cos = np.einsum("ij,ij->i", ba, bc) / (nba * nbc + 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


# ----------------------------- step 2: shape ----------------------------
def compute_angles(df):
    out = pd.DataFrame({"frame": df["frame"], "time_s": df["time_s"]})
    for ang, (j1, j2, j3) in ANGLE_DEFS.items():
        best_side, best_vis, best_vals = "left", -1.0, None
        for side in ("left", "right"):
            names = [f"{side}_{j1}", f"{side}_{j2}", f"{side}_{j3}"]
            vis = _vis_mean(df, names)
            if vis > best_vis:
                best_vis, best_side = vis, side
                best_vals = _angle(_xy(df, names[0]), _xy(df, names[1]), _xy(df, names[2]))
        out[f"{ang}_deg"] = best_vals
        out[f"{ang}_side"] = best_side
    # Body-line lean: angle of mid-shoulder->mid-hip vs. vertical (0 deg = perfectly stacked).
    ms = (_xy(df, "left_shoulder") + _xy(df, "right_shoulder")) / 2
    mh = (_xy(df, "left_hip") + _xy(df, "right_hip")) / 2
    v = mh - ms
    out["body_lean_deg"] = np.degrees(np.arctan2(np.abs(v[:, 0]), np.abs(v[:, 1]) + 1e-9))
    return out


# ----------------------------- step 3: sway -----------------------------
def camera_side(df):
    """The side of the body the camera sees better over the whole clip."""
    joints = ("shoulder", "elbow", "wrist", "hip")
    vis = {s: _vis_mean(df, [f"{s}_{j}" for j in joints]) for s in ("left", "right")}
    return max(vis, key=vis.get)


def compute_com(df):
    """COM from the same body segments in every frame. If one of them is not
    tracked, the frame has no COM."""
    side = camera_side(df)
    com, total = np.zeros((len(df), 2)), 0.0
    for names, w in SEGMENTS:
        pts = np.mean([_xy(df, n.replace("S_", side + "_")) for n in names], axis=0)
        com += w * pts                      # NaN if any landmark is missing
        total += w
    return com / total


def torso_scale(df):
    ms = (_xy(df, "left_shoulder") + _xy(df, "right_shoulder")) / 2
    mh = (_xy(df, "left_hip") + _xy(df, "right_hip")) / 2
    return float(np.nanmedian(np.linalg.norm(ms - mh, axis=1)))


def sway_metrics(com, scale):
    """Postural-sway summary from a COM trajectory (normalized by torso length)."""
    c = (com - np.nanmean(com, axis=0)) / (scale + 1e-9)
    good = ~np.isnan(c).any(axis=1)
    c = c[good]
    if len(c) < 3:
        return dict(sway_path_length=np.nan, sway_rms=np.nan,
                    sway_ellipse95_area=np.nan, sway_mean_speed=np.nan)
    disp = np.linalg.norm(np.diff(c, axis=0), axis=1)
    cov = np.cov(c.T)
    area95 = float(np.pi * 5.991 * np.sqrt(max(np.linalg.det(cov), 0.0)))
    return dict(
        sway_path_length=float(np.sum(disp)),
        sway_rms=float(np.sqrt(np.mean(np.sum(c ** 2, axis=1)))),
        sway_ellipse95_area=area95,
        sway_mean_speed=float(np.mean(disp)),
    )


# ----------------------------- step 4: start and end --------------------
def _segments_3(n):
    q = max(n // 4, 1)
    return slice(0, q), slice(q, n - q), slice(n - q, n)


def fatigue_metrics(com, scale, angles_df):
    """Compare first vs. last quarter of the hold (25% / 50% / 25%)."""
    n = len(com)
    first, _mid, last = _segments_3(n)
    c = (com - np.nanmean(com, axis=0)) / (scale + 1e-9)

    def seg_rms(s):
        cc = c[s][~np.isnan(c[s]).any(axis=1)]
        return float(np.sqrt(np.mean(np.sum(cc ** 2, axis=1)))) if len(cc) else np.nan

    speed = np.linalg.norm(np.diff(c, axis=0), axis=1)

    def seg_tremor(s):
        sp = speed[s][~np.isnan(speed[s])]
        return float(np.std(sp)) if len(sp) else np.nan

    drift = float(np.linalg.norm(np.nanmean(c[last], axis=0) - np.nanmean(c[first], axis=0)))
    rms_first, rms_last = seg_rms(first), seg_rms(last)
    # Angle drift: how much the body line degrades fresh -> fatigued.
    lean = angles_df["body_lean_deg"].to_numpy(float)
    lean_first = np.nanmean(lean[first]) if n else np.nan
    lean_last = np.nanmean(lean[last]) if n else np.nan
    return dict(
        sway_rms_first=rms_first,
        sway_rms_last=rms_last,
        fatigue_sway_ratio=float(rms_last / (rms_first + 1e-9)),
        tremor_first=seg_tremor(first),
        tremor_last=seg_tremor(last),
        com_drift=drift,
        body_lean_first_deg=float(lean_first),
        body_lean_last_deg=float(lean_last),
        body_lean_increase_deg=float(lean_last - lean_first),
    )


# ----------------------------- hold detection ------------------------------
def steadiest_window(com, scale, win_frames, smooth=9, step=5):
    """Return [i0,i1) of the contiguous `win_frames`-length window with the lowest
    mean COM speed."""
    n = len(com)
    w = int(win_frames)
    if n <= w or w < 10:
        return 0, n
    c = (com - np.nanmean(com, axis=0)) / (scale + 1e-9)
    speed = np.concatenate([[0.0], np.linalg.norm(np.diff(c, axis=0), axis=1)])
    speed = np.where(np.isnan(speed), np.nanmax(speed), speed)   # untracked is not a hold
    sm = pd.Series(speed).rolling(smooth, center=True, min_periods=1).mean().to_numpy()
    best_mean, best_i0 = np.inf, 0
    for i in range(0, n - w + 1, max(step, 1)):
        mu = float(np.nanmean(sm[i:i + w]))
        if mu < best_mean:
            best_mean, best_i0 = mu, i
    return best_i0, best_i0 + w


def find_handstand(df, max_lean=20.0, trim_s=0.5):
    """Longest stretch where the athlete is upside down with the line from the
    shoulders to the hips within max_lean degrees of vertical. The first and last
    half second are cut off, since they still have some of the kick up and the way
    down in them."""
    v = (_xy(df, "left_hip") + _xy(df, "right_hip")
         - _xy(df, "left_shoulder") - _xy(df, "right_shoulder"))
    lean = np.degrees(np.arctan2(np.abs(v[:, 0]), -v[:, 1]))     # 0 = hips over shoulders
    idx = np.where(lean <= max_lean)[0]
    if len(idx) == 0:
        sys.exit("no handstand found in this clip")
    run = max(np.split(idx, np.where(np.diff(idx) > 1)[0] + 1), key=len)
    t = df["time_s"].to_numpy(float)
    keep = run[(t[run] >= t[run[0]] + trim_s) & (t[run] <= t[run[-1]] - trim_s)]
    return int(keep[0]), int(keep[-1]) + 1


def pack(folder, keep=None):
    """Replace each landmark file with a small .csv.gz that has the columns we use."""
    for f in glob.glob(os.path.join(folder, "*_landmarks.csv")):
        d = pd.read_csv(f)
        names = keep or LANDMARK_NAMES
        cols = [f"{n}_{c}" for n in names for c in ("x", "y", "vis")]
        d[["frame", "time_s", "width", "height"] + cols].to_csv(
            f + ".gz", index=False, compression={"method": "gzip", "mtime": 1})
        os.remove(f)


# ----------------------------- driver -------------------------------------
def analyze(csv_path, out_dir=None, target_hold_s=None, max_lean=20.0, trim_s=0.5, between=None):
    """Measure one hold. A handstand is found from the body angle. For other poses, pass
    between=(start, end) in seconds, or target_hold_s for the steadiest stretch of that
    length (inside `between`, if both are given)."""
    df_full = load_and_clean(csv_path)
    if between:
        a, b = (between[0], between[1]) if target_hold_s else (between[0] + trim_s, between[1] - trim_s)
        df_full = df_full[df_full["time_s"].between(a, b)].reset_index(drop=True)
    name = os.path.splitext(os.path.basename(csv_path))[0].split("_landmarks")[0]
    out_dir = out_dir or os.path.dirname(csv_path)

    angles_full = compute_angles(df_full)
    com_full = compute_com(df_full)
    scale = torso_scale(df_full)

    if target_hold_s:
        t = df_full["time_s"].to_numpy(float)
        dt = np.nanmedian(np.diff(t)) if len(t) > 1 else 1 / 30.0
        fps = 1.0 / dt if dt > 0 else 30.0
        i0, i1 = steadiest_window(com_full, scale, int(round(target_hold_s * fps)))
    elif between:
        i0, i1 = 0, len(df_full)
    else:
        i0, i1 = find_handstand(df_full, max_lean, trim_s)
    angles = angles_full.iloc[i0:i1].reset_index(drop=True)
    com = com_full[i0:i1]
    t = df_full["time_s"].to_numpy(float)
    t_end = t[min(i1, len(t) - 1)]

    perframe = angles.copy()
    perframe["com_x"] = com[:, 0]
    perframe["com_y"] = com[:, 1]
    perframe_path = os.path.join(out_dir, f"{name}_metrics.csv")
    perframe.to_csv(perframe_path, index=False)

    summary = {"video": name, "n_frames": int(len(angles)),
               "full_frames": int(len(df_full)),
               "hold_start_s": round(float(t[i0]), 2),
               "hold_end_s": round(float(t_end), 2),
               "hold_duration_s": round(float(t_end - t[i0]), 2),
               "torso_scale": scale,
               "com_tracked": float(np.mean(~np.isnan(com).any(axis=1)))}
    for k in ANGLE_KEYS:
        col = angles[f"{k}_deg"].to_numpy(float)
        summary[f"{k}_mean_deg"] = float(np.nanmean(col))
        summary[f"{k}_std_deg"] = float(np.nanstd(col))
    summary["body_lean_mean_deg"] = float(np.nanmean(angles["body_lean_deg"]))
    summary.update(sway_metrics(com, scale))
    summary.update(fatigue_metrics(com, scale, angles))

    summary_path = os.path.join(out_dir, f"{name}_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"ANALYZED {name}: hold {summary['hold_duration_s']}s "
          f"({len(angles)}/{len(df_full)} frames)")
    return summary


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: python code/metrics.py <landmarks.csv>")
    analyze(sys.argv[1])
