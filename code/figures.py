#!/usr/bin/env python3
"""
figures.py - the charts in the paper, drawn from the saved results.

    python code/figures.py      (the 3D figures are in code/figures3d.py)
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES, FIG = os.path.join(ROOT, "results"), os.path.join(ROOT, "figures")
BLUE, ORANGE, INK = "#1f6f9f", "#F28C28", "#0f2027"
plt.rcParams.update({"font.size": 8.5, "font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"], "pdf.fonttype": 42,
                     "text.color": "#0f2027", "axes.labelcolor": "#0f2027", "xtick.color": "#4a6370", "ytick.color": "#4a6370", "axes.edgecolor": "#9db4bf",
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


def match():
    """How closely arms and trunk move together, next to 500 stiff bodies per hold."""
    d = pd.read_csv(os.path.join(RES, "segments.csv")).sort_values("match")
    y = np.arange(len(d))
    fig, ax = plt.subplots(figsize=(3.4, 2.75))
    for i, r in zip(y, d.itertuples()):
        ax.plot([r.stiff_match_low, r.stiff_match_high], [i, i], color="#c9d8e0", lw=8, solid_capstyle="butt", zorder=1)
        ax.plot([r.match_low, r.match_high], [i, i], color=BLUE, lw=1.3, zorder=2)
    ax.plot(d.match, y, "o", ms=5.5, color=BLUE, mec="white", mew=.8, zorder=3, label="measured, with 95% interval")
    ax.plot([], [], "s", ms=6.5, color="#c9d8e0", label="500 stiff bodies")
    ax.set_yticks(y); ax.set_yticklabels([label(t) for t in d.trial]); ax.set_xlim(-1.02, 1.02); ax.set_ylim(-.6, len(d) + .75)
    ax.set_xticks([-1, -.5, 0, .5, 1]); ax.set_xlabel("Match between arm lean and trunk lean")
    ax.grid(axis="y", visible=False)
    ax.legend(ncol=2, loc="upper center", fontsize=7.2, handletextpad=.3, columnspacing=1, bbox_to_anchor=(.45, 1.03))
    save(fig, "fig_match")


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


if __name__ == "__main__":
    os.makedirs(FIG, exist_ok=True)
    for f in (match, fatigue, flicker, yoga):
        f()
