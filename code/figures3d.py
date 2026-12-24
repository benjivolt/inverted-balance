#!/usr/bin/env python3
"""
figures3d.py - the 3D figures: one hold spread out in time, and the two link bodies.

    pip install -r requirements-3d.txt
    python code/figures3d.py

Uses the cut out frames in assets/frames and the saved points in results/. All joint lines
are the real tracked points, in torso lengths.
"""
import glob
import json
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyvista as pv
from PIL import Image

import metrics
import segments

np.seterr(all="ignore")          # numpy on a Mac warns about harmless values here
ROOT = segments.ROOT
FIG = os.path.join(ROOT, "figures")
NAVY, DEEP, BLUE, SKY, AMBER, PALE = "#0f2027", "#2c5364", "#1f6f9f", "#36BCF7", "#F28C28", "#dfe9ee"
STEP = 1.02           # distance between two cut outs, in torso lengths


def hold(name="handstand_06"):
    """Points of the hold in torso lengths, with the hand at zero and the floor at zero."""
    df = metrics.load_and_clean(os.path.join(ROOT, "results", "landmarks", f"{name}_landmarks.csv.gz"))
    a, b = metrics.find_handstand(df)
    df = df.iloc[a:b]
    scale, side = metrics.torso_scale(df), metrics.camera_side(df)
    hand = metrics._xy(df, f"{side}_wrist").mean(0)
    to3 = lambda p: np.c_[-(p[:, 0] - hand[0]) / scale, -(p[:, 1] - hand[1]) / scale]
    joints = {n: to3(metrics._xy(df, f"{side}_{n}")) for n in ("wrist", "elbow", "shoulder", "hip")}
    joints["com"] = to3(metrics.compute_com(df))
    return df, joints, scale, hand


def tube(points, radius, every=1):
    """A round line. For long traces only every few frames are used, so the bends stay smooth."""
    p = np.asarray(points, float)
    if every > 1:
        p = np.vstack([p[:-1:every], p[-1:]])
        return pv.Spline(p, len(p) * 4).tube(radius=radius, n_sides=24)
    return pv.lines_from_points(p).tube(radius=radius, n_sides=24, capping=True)


def pixel(p, q):
    """Where a 3D point lands in the picture."""
    r = p.renderer
    r.SetWorldPoint(*map(float, q), 1.0)
    r.WorldToDisplay()
    x, y, _ = r.GetDisplayPoint()
    return x, p.window_size[1] - y


def write(im, notes, name, ink=NAVY, scale=1.0, wide=None):
    """Save a picture with words on it. notes: (x, y, text, size, align, color)"""
    h, w = im.shape[:2]
    fig = plt.figure(figsize=(w / 300, h / 300), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1]); ax.imshow(im); ax.axis("off"); ax.set_xlim(0, w); ax.set_ylim(h, 0)
    for x, y, t, size, ha, *c in notes:
        ax.text(x, y, t, fontsize=size * scale, ha=ha, va="center", color=c[0] if c else ink, family="Helvetica")
    fig.canvas.draw()
    out = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3])
    plt.close(fig)
    if wide:
        out = out.resize((wide, round(out.height * wide / out.width)), Image.LANCZOS)
    out.save(name, quality=90)


def spacetime(dark=False, size=(3000, 1270), angle=0.0, zoom=1.4, up=.09, look=(.14, 0, .97)):
    df, joints, scale, hand = hold()
    files = sorted(glob.glob(os.path.join(ROOT, "assets", "frames", "hs06_*.png")))
    want = [int(re.search(r"_(\d+)\.png", f).group(1)) for f in files]
    first, last = df.frame.iloc[0], df.frame.iloc[-1]
    along = lambda f: (np.asarray(f, float) - first) / (last - first) * STEP * (len(files) - 1)
    p = pv.Plotter(off_screen=True, window_size=size, lighting="none")
    p.enable_anti_aliasing("ssaa")
    p.enable_depth_peeling(12)
    p.set_background(NAVY, top=DEEP) if dark else p.set_background("white")
    p.add_light(pv.Light(position=(4, -10, 10), light_type="scene light", intensity=.75))
    p.add_light(pv.Light(position=(-8, -4, 5), light_type="scene light", intensity=.45))
    wide, tall = 1080 / 1920 / scale, 1 / scale
    x0, z0 = hand[0] / scale, hand[1] / scale            # left edge and top edge of the frame
    end = along(last)
    line = "#5f8798" if dark else "#c3d2da"
    for y in np.arange(-.75, 1.0, .25):
        p.add_mesh(pv.Line((-.55, y, -.11), (end + .75, y, -.11)), color=line, line_width=2, opacity=.6, lighting=False)
    for t in along(want):
        p.add_mesh(pv.Line((t, -.75, -.11), (t, .75, -.11)), color=line, line_width=3, opacity=.9, lighting=False)
    for f, t in zip(files, along(want)):
        quad = pv.PolyData(np.array([[t, x0, z0 - tall], [t, x0 - wide, z0 - tall], [t, x0 - wide, z0], [t, x0, z0]]), [4, 0, 1, 2, 3])
        quad.active_texture_coordinates = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
        p.add_mesh(quad, texture=pv.Texture(np.array(Image.open(f))), lighting=False)
    t = along(df.frame)
    for n, c, r in (("wrist", PALE if dark else "#7b97a5", .014), ("shoulder", SKY if dark else BLUE, .02), ("hip", SKY if dark else BLUE, .02), ("com", AMBER, .026)):
        q = joints[n]
        p.add_mesh(tube(np.c_[t, q[:, 0], q[:, 1]], r, 5), color=c, smooth_shading=True, ambient=.45, diffuse=.7, specular=.25)
    for f, tt in zip(want, along(want)):
        i = int(np.argmin(np.abs(df.frame.to_numpy() - f)))
        body = np.array([[tt - .012, *joints[n][i]] for n in ("wrist", "elbow", "shoulder", "hip")])
        for a, b, c in ((0, 2, SKY if dark else BLUE), (2, 3, "#ffffff" if dark else NAVY)):
            p.add_mesh(tube(body[[a, b]], .013), color=c, ambient=.6)
        for q in body[[0, 2, 3]]:
            p.add_mesh(pv.Sphere(radius=.04, center=q), color="white", ambient=.6, smooth_shading=True)
    look = np.array([end / 2 + look[0], look[1], look[2]])
    q = np.radians(-40 + angle)
    p.camera.position = look + 14 * np.array([np.sin(q) * np.cos(up), -np.cos(q) * np.cos(up), np.sin(up)])
    p.camera.focal_point, p.camera.up = look, (0, 0, 1)
    p.camera.parallel_projection = True
    p.camera.parallel_scale = zoom
    p.camera.clipping_range = (.1, 60)
    im = p.screenshot(None, return_img=True)
    marks = {n: pixel(p, (end + .1, *joints[n][-1])) for n in joints}
    marks["times"] = [(*pixel(p, (tt, -.62, -.11)), (f - first) / (last - first) * (df.time_s.iloc[-1] - df.time_s.iloc[0])) for f, tt in zip(want, along(want))]
    p.close()
    return im, marks


def limb(g, a, b, r1, r2):
    """Distance from every grid point to a round limb that gets thinner from a to b."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ab = b - a
    t = np.clip(((g - a) @ ab) / (ab @ ab), 0, 1)
    return np.linalg.norm(g - a - t[:, None] * ab, axis=1) - (r1 + (r2 - r1) * t)


def egg(g, c, r, up):
    """Distance to an egg shape with half widths r, turned so its long side points up."""
    up = np.asarray(up, float); side = np.array([1., 0, 0]); front = np.cross(up, side)
    q = np.c_[(g - c) @ side, (g - c) @ front, (g - c) @ up] / r
    k = np.linalg.norm(q, axis=1)
    return (k - 1) * min(r)


def melt(a, b, k):
    """Join two shapes with a soft seam."""
    h = np.clip(.5 + .5 * (b - a) / k, 0, 1)
    return b + (a - b) * h - k * h * (1 - h)


def body(arm, trunk, fine=.021):
    """A smooth body in a handstand, 1 torso length from shoulder to hip. Leans in degrees.
    It is a drawing to explain the idea, not a scan."""
    d = lambda q: np.array([0, np.sin(np.radians(q)), np.cos(np.radians(q))])
    top = 1.12 * d(arm); hip = top + d(trunk)
    xs, ys, zs = np.arange(-.62, .62, fine), np.arange(-1.15, 1.5, fine), np.arange(-.12, 4.15, fine)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    g = np.c_[gx.ravel(order="F"), gy.ravel(order="F"), gz.ravel(order="F")]
    arms, rest = np.full(len(g), 9.), np.full(len(g), 9.)
    for s in (-1, 1):
        o = np.array([s * .36, 0, 0]); el = o + .56 * d(arm) + [s * .02, 0, 0]; sh = np.array([s * .33, 0, 0]) + top
        one = melt(limb(g, o + .02 * d(arm), el, .048, .072), limb(g, el, sh, .068, .098), .05)
        one = melt(one, limb(g, o + [0, -.03, 0], o + [s * .02, -.2, -.035], .046, .026), .05)
        arms = np.minimum(arms, melt(one, egg(g, sh, (.12, .12, .13), d(arm)), .06))
        h = hip + [s * .125, 0, 0]; kn = h + .84 * d(trunk * .75) + [-s * .035, 0, 0]; an = kn + .8 * d(trunk * .55) + [-s * .03, 0, 0]
        leg = melt(limb(g, h, kn, .15, .092), limb(g, kn, an, .084, .046), .07)
        leg = melt(leg, egg(g, kn + .22 * d(trunk * .55) + [0, .035, 0], (.075, .08, .2), d(trunk * .55)), .08)
        leg = melt(leg, limb(g, an, an + .27 * d(trunk * .4) + [0, -.03, 0], .046, .026), .05)
        rest = melt(rest, leg, .05)
    chest = melt(egg(g, top + .24 * d(trunk), (.31, .185, .36), d(trunk)), egg(g, top + .62 * d(trunk), (.225, .14, .36), d(trunk)), .14)
    chest = melt(chest, egg(g, hip - .02 * d(trunk), (.235, .165, .22), d(trunk)), .12)
    chest = melt(chest, limb(g, top + [-.27, 0, 0], top + [.27, 0, 0], .1, .1), .1)
    rest = melt(rest, chest, .1)
    head = top - .33 * d(trunk) + [0, -.075, 0]
    rest = melt(rest, limb(g, top + .05 * d(trunk), head, .078, .072), .06)
    rest = melt(rest, egg(g, head - .03 * d(trunk), (.112, .14, .165), d(trunk)), .04)
    grid = pv.ImageData(dimensions=(len(xs), len(ys), len(zs)), spacing=(fine,) * 3, origin=(xs[0], ys[0], zs[0]))
    grid["d"], grid["part"] = melt(arms, rest, .06), np.clip(.5 + (arms - rest) / .02, 0, 1)
    return grid.contour([0], scalars="d", method="flying_edges").smooth_taubin(n_iter=20).sample(grid), top, hip


def two_bodies(follow, size=(1500, 1900), far=13):
    """The same lean of the arms, with a trunk that follows or a trunk that stays."""
    from matplotlib.colors import LinearSegmentedColormap
    p = pv.Plotter(off_screen=True, window_size=size, lighting="none")
    p.enable_anti_aliasing("ssaa"); p.enable_depth_peeling(16); p.set_background("white")
    for pos, k in (((-9, -7, 9), .85), ((7, -9, 3), .35), ((3, 9, 7), .35)):
        p.add_light(pv.Light(position=pos, light_type="scene light", intensity=k))
    cmap = LinearSegmentedColormap.from_list("two", [SKY, DEEP])
    for lean, op in ((-far, .2), (far, .2), (0, 1)):
        m, _, _ = body(lean, 6 + follow * lean)
        p.add_mesh(m, scalars="part", cmap=cmap, clim=(0, 1), show_scalar_bar=False, smooth_shading=True, opacity=op,
                   ambient=.3, diffuse=.78, specular=.22, specular_power=22)
    p.add_mesh(pv.Disc(center=(0, 0, -.09), inner=0, outer=.95, normal=(0, 0, 1), c_res=90), color="#e8eff3", lighting=False)
    look = np.array([0, .02, 1.98])
    q = np.radians(-66)
    p.camera.position = look + 14 * np.array([np.sin(q) * np.cos(.1), -np.cos(q) * np.cos(.1), np.sin(.1)])
    p.camera.focal_point, p.camera.up = look, (0, 0, 1)
    p.camera.parallel_projection, p.camera.parallel_scale = True, 2.2
    p.camera.clipping_range = (.1, 60)
    im = p.screenshot(None, return_img=True)
    p.close()
    return np.fliplr(im)


def path3d(a, b, t, reach, color, stiff=False, dark=False, size=(1500, 1500), tall=3.0, ghost=None):
    """Two numbers over time as a 3D line, with its shadow on the floor. Everything on the floor
    is drawn on the same scale, from -reach to reach. Returns the picture and its label spots."""
    p = pv.Plotter(off_screen=True, window_size=size, lighting="none")
    p.enable_anti_aliasing("ssaa"); p.enable_depth_peeling(8); p.set_background(NAVY if dark else "white")
    for pos, k in (((-6, -9, 9), .8), ((8, -4, 5), .4)):
        p.add_light(pv.Light(position=pos, light_type="scene light", intensity=k))
    a, b, z = np.asarray(a) / reach, np.asarray(b) / reach, np.asarray(t, float)
    z = (z - z[0]) / 11.3 * tall + .12                     # the longest hold fills the full height
    grid = "#3b5b69" if dark else "#d3dfe5"
    p.add_mesh(pv.Plane(center=(0, 0, -.012), direction=(0, 0, 1), i_size=2, j_size=2), color="#16303a" if dark else "#f4f8fa", lighting=False)
    for q in np.linspace(-1, 1, 9):
        for l in (((q, -1, 0), (q, 1, 0)), ((-1, q, 0), (1, q, 0))):
            p.add_mesh(pv.Line(*l), color=grid, line_width=5 if q == 0 else 2, lighting=False)
    if stiff:
        p.add_mesh(tube([(-1, -1, .006), (1, 1, .006)], .013), color=AMBER, lighting=False)
    p.add_mesh(tube(np.c_[a, b, np.full(len(a), .01)], .009, 4), color="#6f8f9d" if dark else "#9db4bf", lighting=False)
    p.add_mesh(tube(np.c_[a, b, z], .026, 5), color=color, smooth_shading=True, ambient=.35, diffuse=.75, specular=.35, specular_power=25)
    for i in (0, -1):
        p.add_mesh(pv.Sphere(radius=.055, center=(a[i], b[i], z[i])), color="white" if i else color, ambient=.5, smooth_shading=True)
        p.add_mesh(pv.Line((a[i], b[i], 0), (a[i], b[i], z[i])), color=grid, line_width=3, lighting=False)
    look = np.array([0, 0, 1.22])
    p.camera.position = look + 14 * np.array([.62, -.62, .47])
    p.camera.focal_point, p.camera.up = look, (0, 0, 1)
    p.camera.parallel_projection, p.camera.parallel_scale = True, 2.05
    p.camera.clipping_range = (.1, 60)
    im = p.screenshot(None, return_img=True)
    spot = {k: pixel(p, q) for k, q in dict(x=(0, -1.3, 0), y=(1.3, 0, 0), start=(a[0], b[0], z[0]), end=(a[-1], b[-1], z[-1]), stiff=(1, 1, .02),
                                            xlo=(-1, -1.13, 0), xhi=(.86, -1.13, 0), ylo=(1.13, -.86, 0), yhi=(1.13, 1, 0)).items()}
    p.close()
    return im, spot


def lean_paths(out, dark=False, name="fig_lean_paths.jpg", wide=None):
    """Arm lean against trunk lean over time: a hold where the trunk stayed, and one where it followed."""
    ims, notes, reach = [], [], 5
    for i, (n, title) in enumerate((("handstand_06", "HS06, the trunk stayed"), ("handstand_03", "HS03, the trunk partly followed"))):
        a, b, t = segments.pair(n, clock=True)
        lean = lambda u, v: np.degrees((segments.lean(a[u], a[v]) + segments.lean(b[u], b[v])) / 2)
        arm, trunk = -lean("wrist", "shoulder"), -lean("shoulder", "hip")
        im, s = path3d(arm, trunk, t, reach, SKY if dark else BLUE if i == 0 else DEEP, stiff=True, dark=dark)
        ims.append(im); w = 1500 * i
        notes += [(w + 750, 60, title, 13, "center"), (w + s["x"][0] - 40, s["x"][1] + 40, "arm lean", 11, "center"), (w + s["y"][0] + 50, s["y"][1] + 40, "trunk lean", 11, "center"),
                  (w + s["stiff"][0] - 10, s["stiff"][1] - 34, "stiff body", 10, "right", AMBER if dark else "#b5610c"),
                  (w + s["end"][0] + 38, s["end"][1] - 34, f"{t[-1]:.1f} s", 11, "left"), (w + s["start"][0] - (40 if i == 0 else 110), s["start"][1] - 26, "start", 11, "right")]
        for k in ("xlo", "xhi", "ylo", "yhi"):
            notes.append((w + s[k][0], s[k][1] + 34, ("-" if k.endswith("lo") else "+") + f"{reach}°", 9, "center", "#a9c1cc" if dark else "#5b7480"))
    write(np.hstack(ims), notes, os.path.join(out, name), "white" if dark else NAVY, wide=wide)


def sway_paths(out, dark=False, name="fig_sway_paths.jpg", wide=None):
    """The center of mass over time in the best and the worst hold."""
    q = pd.read_csv(os.path.join(ROOT, "results", "scores_handstand.csv"))
    ims, notes, reach = [], [], .12
    for i, (r, c) in enumerate(((q.iloc[0], SKY if dark else BLUE), (q.iloc[-1], AMBER))):
        m = pd.read_csv(os.path.join(ROOT, "results", r.trial + "_metrics.csv")).dropna(subset=["com_x"])
        k = json.load(open(os.path.join(ROOT, "results", r.trial + "_summary.json")))["torso_scale"]
        x, y, t = -(m.com_x - m.com_x.mean()) / k, -(m.com_y - m.com_y.mean()) / k, (m.time_s - m.time_s.iloc[0]).to_numpy()
        im, s = path3d(x, y, t, reach, c, dark=dark)
        im = im[430:]; ims.append(im); w = 1500 * i; f = lambda z: z - 430
        notes += [(w + 750, 60, f"{r.trial.replace('handstand_', 'HS')}, score {r.HQS_full_B3:.0f}", 13, "center"), (w + s["x"][0] - 40, f(s["x"][1]) + 40, "sideways", 11, "center"),
                  (w + s["y"][0] + 60, f(s["y"][1]) + 40, "up and down", 11, "center"), (w + s["end"][0] + 38, f(s["end"][1]) - 34, f"{t[-1]:.1f} s", 11, "left"), (w + s["start"][0] - 40, f(s["start"][1]) - 26, "start", 11, "right")]
        for z in ("xlo", "xhi", "ylo", "yhi"):
            notes.append((w + s[z][0], f(s[z][1]) + 34, ("-" if z.endswith("lo") else "+") + f"{reach}", 9, "center", "#a9c1cc" if dark else "#5b7480"))
    write(np.hstack(ims), notes, os.path.join(out, name), "white" if dark else NAVY, wide=wide)


def spacetime_figure(out):
    im, m = spacetime()
    size = 9.5
    right = m["hip"][0] + 118
    notes = [(right, m[k][1] + dy, v, size, "left") for k, v, dy in (("hip", "hip", 0), ("com", "center of mass", -14), ("shoulder", "shoulder", 14), ("wrist", "hand", 0))]
    notes += [(x - 14, y + 20, f"{t:.0f} s" if i else "0 s", size, "center", "#5b7480") for i, (x, y, t) in enumerate(m["times"])]
    write(im, notes, os.path.join(out, "fig_spacetime.jpg"))


def bodies_figure(out):
    im = np.hstack([two_bodies(1)[:, 150:-250], two_bodies(0)[:, 150:-250]])
    w = im.shape[1] // 2
    im = np.vstack([np.full((190, *im.shape[1:]), 255, np.uint8), im])
    notes = [(w / 2, 55, "One piece", 15, "center"), (w / 2, 130, "the trunk follows the arms", 12, "center", "#4a6370"),
             (w * 1.5, 55, "Trunk held", 15, "center"), (w * 1.5, 130, "the shoulders open and close", 12, "center", "#4a6370")]
    write(im, notes, os.path.join(out, "fig_bodies.jpg"))


if __name__ == "__main__":
    pv.OFF_SCREEN = True
    out = sys.argv[1] if len(sys.argv) > 1 else FIG
    for f in (spacetime_figure, bodies_figure, lean_paths, sway_paths):
        f(out)
