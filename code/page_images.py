#!/usr/bin/env python3
"""
page_images.py - the pictures on the front page, in dark blue, drawn from the saved results.

    pip install -r requirements-3d.txt
    python code/page_images.py
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyvista as pv
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

import figures3d as f3

ROOT = f3.ROOT
OUT = os.path.join(ROOT, "assets")
NAVY, SKY, AMBER, SOFT, MID = f3.NAVY, f3.SKY, f3.AMBER, "#a9c1cc", "#3b5b69"


def cover():
    im, _ = f3.spacetime(dark=True, size=(2560, 1280), zoom=2.12, look=(-.79, .73, 1.4))
    notes = [(120, 330, "Inverted", 32, "left", "white"), (120, 470, "Balance", 32, "left", "white")]
    notes += [(124, 610 + 58 * i, t, 11.5, "left", "#d5e4eb") for i, t in enumerate(("Splitting handstand sway", "between the hands and", "the shoulders with one", "phone camera"))]
    f3.write(im, notes, os.path.join(OUT, "cover.jpg"), "white")


def bodies(frames=36, size=(1000, 1160), far=9):
    """The same lean of the arms two times: a trunk that follows, and a trunk that is held."""
    cmap = LinearSegmentedColormap.from_list("two", [SKY, "#dbe8ee"])
    q, shots = np.radians(-66), []
    for lean in far * np.sin(np.linspace(0, 2 * np.pi, frames, endpoint=False)):
        pair = []
        for follow in (1, 0):
            p = pv.Plotter(off_screen=True, window_size=size, lighting="none")
            p.enable_anti_aliasing("ssaa"); p.set_background(NAVY)
            for pos, k in (((-9, -7, 9), .85), ((7, -9, 3), .35), ((3, 9, 7), .3)):
                p.add_light(pv.Light(position=pos, light_type="scene light", intensity=k))
            m, _, _ = f3.body(lean, 4 + follow * lean, fine=.03)
            p.add_mesh(m, scalars="part", cmap=cmap, clim=(0, 1), show_scalar_bar=False, smooth_shading=True, ambient=.25, diffuse=.8, specular=.2, specular_power=22)
            p.add_mesh(pv.Disc(center=(0, 0, -.09), inner=0, outer=.95, normal=(0, 0, 1), c_res=90), color="#1b3a47", lighting=False)
            look = np.array([0, .02, 1.98])
            p.camera.position = look + 14 * np.array([np.sin(q) * np.cos(.1), -np.cos(q) * np.cos(.1), np.sin(.1)])
            p.camera.focal_point, p.camera.up = look, (0, 0, 1)
            p.camera.parallel_projection, p.camera.parallel_scale = True, 2.2
            pair.append(np.fliplr(p.screenshot(None, return_img=True))); p.close()
        im = np.hstack(pair)
        im = np.vstack([np.full((170, *im.shape[1:]), (15, 32, 39), np.uint8), im])
        path = os.path.join(OUT, "_frame.png")
        f3.write(im, [(500, 56, "One stiff piece", 16, "center", "white"), (500, 128, "the trunk follows the arms", 12.5, "center", SOFT),
                      (1500, 56, "Trunk held", 16, "center", "white"), (1500, 128, "the shoulders open and close", 12.5, "center", SOFT)], path, "white", wide=1000)
        shots.append(Image.open(path).convert("RGB")); os.remove(path)
    table = shots[frames // 4].quantize(96, method=Image.MEDIANCUT)
    shots = [s.quantize(palette=table, dither=Image.Dither.NONE) for s in shots]
    shots[0].save(os.path.join(OUT, "bodies.gif"), save_all=True, append_images=shots[1:], duration=80, loop=0, optimize=True)


def style(ax):
    ax.set_facecolor(NAVY); ax.tick_params(colors=SOFT, length=0, labelsize=9)
    for k in ax.spines.values():
        k.set_visible(False)


def match():
    d = pd.read_csv(os.path.join(ROOT, "results", "segments.csv")).sort_values("match")
    y = np.arange(len(d))
    fig, ax = plt.subplots(figsize=(9, 4.3), facecolor=NAVY); style(ax)
    ax.grid(axis="x", color="#213d49", lw=.8); ax.set_axisbelow(True)
    for i, r in zip(y, d.itertuples()):
        ax.plot([r.stiff_match_low, r.stiff_match_high], [i, i], color=MID, lw=13, solid_capstyle="butt")
        ax.plot([r.match_low, r.match_high], [i, i], color=SKY, lw=1.6, alpha=.75)
    ax.plot(d.match, y, "o", ms=9, color=SKY, mec=NAVY, mew=1.5, zorder=3, label="my handstand, with its 95% interval")
    ax.plot([], [], "s", ms=10, color=MID, label="500 stiff bodies with the same lean")
    ax.set_yticks(y); ax.set_yticklabels([t.replace("handstand_", "HS") for t in d.trial]); ax.set_xlim(-1.02, 1.02); ax.set_ylim(-.7, len(d) + .7)
    ax.set_xticks([-1, -.5, 0, .5, 1]); ax.set_xlabel("Match between arm lean and trunk lean (1 = they move as one piece)", color="white", fontsize=10, labelpad=8)
    ax.legend(ncol=2, loc="upper left", fontsize=9.5, frameon=False, labelcolor="white", handletextpad=.3, bbox_to_anchor=(-.005, 1.05))
    fig.savefig(os.path.join(OUT, "match.png"), dpi=190, facecolor=NAVY, bbox_inches="tight", pad_inches=.25); plt.close(fig)


def yoga():
    d = pd.read_csv(os.path.join(ROOT, "results", "yoga", "scores.csv"))
    poses = sorted(d.pose.unique())
    fig, ax = plt.subplots(figsize=(9, 3.9), facecolor=NAVY); style(ax)
    ax.grid(axis="y", color="#213d49", lw=.8); ax.set_axisbelow(True)
    for i, p in enumerate(poses):
        for k, dx, col, mk, name in ((1, -.16, SKY, "o", "correct"), (0, .16, AMBER, "s", "incorrect")):
            v = d[(d.pose == p) & (d.y == k)].HQS_full_B3
            ax.scatter([i + dx] * len(v), v, s=46, color=col, marker=mk, alpha=.85, lw=0, label=name if i == 0 else None)
            ax.plot([i + dx - .12, i + dx + .12], [v.mean()] * 2, color="white", lw=2)
    ax.plot([], [], color="white", lw=2, label="average")
    ax.set_xticks(range(len(poses))); ax.set_xticklabels([p.replace("Chakrasana", "\nChakrasana").replace("Karani", "\nKarani") for p in poses], color="white")
    ax.set_ylabel("Score", color="white", fontsize=10); ax.set_ylim(-4, 118); ax.set_yticks(range(0, 101, 25))
    ax.legend(ncol=3, loc="upper left", fontsize=9.5, frameon=False, labelcolor="white", handletextpad=.3, bbox_to_anchor=(-.005, 1.06))
    fig.savefig(os.path.join(OUT, "yoga.png"), dpi=190, facecolor=NAVY, bbox_inches="tight", pad_inches=.25); plt.close(fig)


if __name__ == "__main__":
    pv.OFF_SCREEN = True
    plt.rcParams["font.family"] = ["Helvetica", "Arial", "DejaVu Sans"]
    os.makedirs(OUT, exist_ok=True)
    cover()
    f3.lean_paths(OUT, dark=True, name="lean_paths.jpg", wide=1800)
    f3.sway_paths(OUT, dark=True, name="sway_paths.jpg", wide=1800)
    match()
    yoga()
    bodies()
