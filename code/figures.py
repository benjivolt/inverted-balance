#!/usr/bin/env python3
"""
figures.py - every figure in the paper, drawn from the saved results.

    python code/figures.py            charts only
    python code/figures.py --photos   also the two photo figures (needs data/*.mov)
"""
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Arc, Ellipse, FancyBboxPatch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES, FIG = os.path.join(ROOT, "results"), os.path.join(ROOT, "figures")
BLUE, ORANGE, GREEN, GREY, INK = "#0072B2", "#D55E00", "#009E73", "#8a8f98", "#1f2933"
plt.rcParams.update({"font.size": 9, "font.family": "serif", "mathtext.fontset": "cm",
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e4e7eb", "axes.axisbelow": True,
                     "legend.frameon": False})


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def clip(name):
    m = pd.read_csv(os.path.join(RES, f"{name}_metrics.csv"))
    return m, json.load(open(os.path.join(RES, f"{name}_summary.json")))


def label(name):
    return name.replace("handstand_", "HS").replace("tuckplanche_", "TP")


def scores():
    return pd.read_csv(os.path.join(RES, "scores_handstand.csv"))


def pipeline():
    steps = [("Phone video", "side view"), ("1. Find the body", "33 points in every frame"),
             ("2. Measure the shape", "elbow, shoulder, body line"),
             ("3. Measure the sway", "upper body center of mass over time"),
             ("4. Compare start and end", "first and last quarter of the hold"),
             ("5. Score the hold", "0 to 100")]
    fig, ax = plt.subplots(figsize=(3.3, 3.9))
    ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, len(steps) * 1.4)
    for i, (a, b) in enumerate(steps):
        y = (len(steps) - 1 - i) * 1.4 + .2
        ax.add_patch(FancyBboxPatch((.6, y), 8.8, 1, boxstyle="round,pad=0.02,rounding_size=0.12",
                                    lw=1, ec=GREY if i == 0 else BLUE, fc="white"))
        ax.text(5, y + .66, a, ha="center", va="center", fontsize=9.5, fontweight="bold", color=INK)
        ax.text(5, y + .28, b, ha="center", va="center", fontsize=8, color=INK)
        if i < len(steps) - 1:
            ax.annotate("", (5, y - .4), (5, y), arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1))
    save(fig, "fig_pipeline")


def angle_def():
    A, B, C = np.array([.15, .82]), np.array([.40, .25]), np.array([.88, .55])
    fig, ax = plt.subplots(figsize=(2.6, 1.9))
    for q in (A, C):
        ax.annotate("", q, B, arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.8))
    for p, t, dx, dy in ((A, "A (hip)", .04, .0), (B, "B (shoulder)", -.12, -.13), (C, "C (elbow)", -.12, .07)):
        ax.scatter(*p, s=36, color=ORANGE, zorder=3)
        ax.text(p[0] + dx, p[1] + dy, t, fontsize=8.5, color=INK)
    a, c = (np.degrees(np.arctan2(*(q - B)[::-1])) for q in (A, C))
    ax.add_patch(Arc(B, .3, .3, theta1=c, theta2=a, color=ORANGE, lw=1.5))
    m = np.radians((a + c) / 2)
    ax.text(B[0] + .2 * np.cos(m), B[1] + .2 * np.sin(m), r"$\theta$", fontsize=12, color=ORANGE)
    ax.set_xlim(0, 1); ax.set_ylim(.05, .95); ax.axis("off")
    save(fig, "fig_angle_def")


def angle_timeline():
    m, _ = clip("handstand_06")          # the longest hold
    t = m.time_s - m.time_s.iloc[0]
    q = len(m) // 4
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    for a, b, s in ((0, q, "first 25%"), (len(m) - q, len(m) - 1, "last 25%")):
        ax.axvspan(t[a], t[b], color="#f0f2f5", lw=0)
        ax.text((t[a] + t[b]) / 2, 196, s, ha="center", va="top", fontsize=7.5, color=INK)
    for c, n, col in (("elbow_deg", "elbow", BLUE), ("shoulder_deg", "shoulder", ORANGE),
                      ("body_lean_deg", "body line", GREEN)):
        ax.plot(t, m[c], color=col, lw=1.4)
        ax.text(t.iloc[-1] * 1.02, m[c].iloc[-10:].mean(), n, color=INK, fontsize=8, va="center")
        ax.plot([t.iloc[-1]] , [m[c].iloc[-1]], "o", ms=3, color=col)
    ax.set_ylim(0, 200); ax.set_xlabel("Time in the hold (s)"); ax.set_ylabel("Angle (degrees)")
    save(fig, "fig_angle_timeline")


def sway():
    s = scores().trial
    fig, axs = plt.subplots(1, 2, figsize=(3.5, 2.1), sharex=True, sharey=True)
    for ax, n, col in zip(axs, (s.iloc[0], s.iloc[-1]), (BLUE, ORANGE)):
        m, j = clip(n)
        c = m[["com_x", "com_y"]].dropna().to_numpy()
        c = (c - c.mean(0)) / j["torso_scale"]
        ax.plot(c[:, 0], -c[:, 1], color=col, lw=.9)
        v, e = np.linalg.eigh(np.cov(c.T * np.array([[1], [-1]])))
        w = 2 * np.sqrt(5.991 * v)
        ax.add_patch(Ellipse((0, 0), w[0], w[1], angle=np.degrees(np.arctan2(e[1, 0], e[0, 0])),
                             fill=False, color=INK, lw=1, ls="--"))
        ax.set_title(f"{label(n)}, HQS {scores().set_index('trial').HQS_full_B3[n]:.0f}", fontsize=9)
        ax.set_aspect("equal")
        ax.set_xlim(-.14, .14)
        ax.set_ylim(-.14, .14)
        ax.set_xlabel("Sideways")
    axs[0].set_ylabel("Up and down")
    save(fig, "fig_sway")


def fatigue():
    s = scores().sort_values("trial")
    d = [clip(n)[1] for n in s.trial]
    x = np.arange(len(d))
    fig, ax = plt.subplots(figsize=(3.4, 2.1))
    ax.bar(x - .2, [j["sway_rms_first"] for j in d], .37, color=BLUE, label="first 25%")
    ax.bar(x + .2, [j["sway_rms_last"] for j in d], .37, color=ORANGE, label="last 25%")
    ax.set_xticks(x); ax.set_xticklabels([label(n) for n in s.trial], fontsize=7, rotation=45)
    ax.set_ylabel("Sway (torso lengths)"); ax.grid(axis="x", visible=False)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.18); ax.legend(ncol=2, loc="upper left", fontsize=8)
    save(fig, "fig_fatigue")


def yoga():
    d = pd.read_csv(os.path.join(RES, "yoga", "scores.csv"))
    poses = sorted(d.pose.unique())
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    for i, p in enumerate(poses):
        for y, dx, col, mk in ((1, -.15, BLUE, "o"), (0, .15, ORANGE, "s")):
            v = d[(d.pose == p) & (d.y == y)].HQS_full_B3
            ax.scatter([i + dx] * len(v), v, s=14, color=col, marker=mk, alpha=.75, lw=0,
                       label=("correct", "incorrect")[1 - y] if i == 0 else None)
            ax.plot([i + dx - .11, i + dx + .11], [v.mean()] * 2, color=INK, lw=1.4)
    names = [p.replace("Chakrasana", "\nChakrasana").replace("Karani", "\nKarani") for p in poses]
    ax.set_xticks(range(len(poses))); ax.set_xticklabels(names, rotation=35, ha="right", fontsize=7)
    ax.set_ylabel("Hold Quality Score"); ax.set_ylim(0, 112); ax.set_yticks(range(0, 101, 25))
    ax.grid(axis="x", visible=False); ax.legend(ncol=2, loc="upper center", fontsize=8, handletextpad=.1)
    save(fig, "fig_yoga")


def legs_when_visible(df):
    """The center of mass we first used: a leg joins in whenever it is tracked."""
    import metrics
    side = metrics.camera_side(df)
    num, tot = metrics.compute_com(df) * .678, np.full(len(df), .678)
    for a, b, w in (("hip", "knee", .200), ("knee", "ankle", .093), ("foot_index", "foot_index", .029)):
        q = (metrics._xy(df, f"{side}_{a}") + metrics._xy(df, f"{side}_{b}")) / 2
        ok = ~np.isnan(q).any(axis=1)
        num[ok] += w * q[ok]
        tot[ok] += w
    return num / tot[:, None]


def flicker():
    import metrics
    name = "handstand_09"
    df = metrics.load_and_clean(os.path.join(RES, "landmarks", name + "_landmarks.csv.gz"))
    m, j = clip(name)
    keep = df.time_s.between(m.time_s.iloc[0], m.time_s.iloc[-1]).to_numpy()
    t = df.time_s[keep] - m.time_s.iloc[0]
    fig, ax = plt.subplots(figsize=(3.4, 2.0))
    for c, col, n in ((legs_when_visible(df), ORANGE, "legs used when visible"),
                      (metrics.compute_com(df), BLUE, "head, trunk and arms only")):
        y = -c[keep, 1] / j["torso_scale"]
        ax.plot(t, y - np.nanmedian(y), color=col, lw=1.3, label=n)
    ax.set_xlabel("Time in the hold (s)")
    ax.set_ylabel("Height of center of\nmass (torso lengths)")
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + (hi - lo) * .4)
    ax.legend(fontsize=7.5, loc="upper left")
    save(fig, "fig_flicker")


def photos():
    import cv2
    from pose_extract import LANDMARK_NAMES, POSE_CONNECTIONS

    def frame(name, share):
        m, _ = clip(name)
        want = int(m.frame.iloc[int(share * (len(m) - 1))])
        d = pd.read_csv(glob.glob(os.path.join(RES, "landmarks", name + "_landmarks.csv*"))[0])
        r = d[d.frame == want].iloc[0]
        cap = cv2.VideoCapture(os.path.join(ROOT, "data", name + ".mov"))
        for _ in range(want + 1):
            ok, im = cap.read()
        h, w = im.shape[:2]
        seen = [r[n + "_vis"] >= .3 for n in LANDMARK_NAMES]
        p = [(int(r[n + "_x"] * w), int(r[n + "_y"] * h)) for n in LANDMARK_NAMES]
        for a, b in POSE_CONNECTIONS:
            if seen[a] and seen[b]:
                cv2.line(im, p[a], p[b], (178, 114, 0), 9)
        for q, s in zip(p, seen):
            if s:
                cv2.circle(im, q, 10, (0, 94, 213), -1)
        return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)

    def strip(items, name, width):
        fig, axs = plt.subplots(1, len(items), figsize=(width, width / len(items) * 16 / 9 + .25))
        for ax, (im, t) in zip(axs, items):
            ax.imshow(im); ax.axis("off"); ax.set_title(t, fontsize=8.5)
        fig.subplots_adjust(wspace=.04)
        fig.savefig(os.path.join(FIG, name + ".jpg"), dpi=300, bbox_inches="tight", pil_kwargs={"quality": 88})
        plt.close(fig)

    s = scores().set_index("trial").HQS_full_B3
    a, b = s.index[0], s.index[-1]
    strip([(frame(a, .5), f"{label(a)}\nHQS {s[a]:.0f}"), (frame(b, .5), f"{label(b)}\nHQS {s[b]:.0f}"),
           (frame("tuckplanche_02", .5), "Tuck planche\nnot scored")], "fig_teaser", 3.4)


if __name__ == "__main__":
    os.makedirs(FIG, exist_ok=True)
    for f in (pipeline, angle_def, angle_timeline, sway, fatigue, flicker, yoga):
        if f is not yoga or os.path.exists(os.path.join(RES, "yoga", "scores.csv")):
            f()
    if "--photos" in sys.argv:
        photos()
