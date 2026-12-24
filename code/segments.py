#!/usr/bin/env python3
"""
segments.py - does a handstand sway like one stiff stick, or do the shoulders move too?

    python code/segments.py

The body is treated as two links in the side view: the arms (wrist to shoulder) and the
trunk (shoulder to hip). For every handstand this script measures

  match   how closely the lean of the trunk moves with the lean of the arms (a correlation).
          A stiff body would give a match close to 1.
  slope   how many degrees the trunk leans when the arms lean by one degree.
          1 = the trunk goes along with the arms, 0 = the trunk stays where it is.
  share   how much of the sideways sway comes from the lean at the hands, and how much from
          the shoulder angle opening and closing (the two shares add up to about 1).

A shoulder point that is slightly wrong changes both links at once, so tracking error can
make a stiff body look loose. This is handled in two ways:
  1. The arm lean comes from one tracking model and the trunk lean from the other, so an
     error made by only one model drops out of the slope.
  2. Every hold is compared with 500 made up stiff bodies that lean by the same amount and
     have the real disagreement between the two models added to them. A hold only counts as
     not stiff if its match is lower than all 500.

Needs results/landmarks (heavy model) and results/landmarks_full (full model).
Writes results/segments.csv and results/segments.json.
"""
import glob
import json
import os

import numpy as np
import pandas as pd

import metrics

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
HEAD, TRUNK, UPPER, FORE, HAND = .081, .497, .056, .032, .012      # Winter's masses
TOTAL = HEAD + TRUNK + UPPER + FORE + HAND


def load(path, times=None):
    """Side view points in torso lengths, y up, for the frames of the hold."""
    df = metrics.load_and_clean(path)
    side = metrics.camera_side(df)
    if times is None:
        a, b = metrics.find_handstand(df)
        times = (df.time_s[a], df.time_s[b - 1])
    keep = df.time_s.between(*times).to_numpy()
    scale = metrics.torso_scale(df)
    names = dict(wrist=f"{side}_wrist", elbow=f"{side}_elbow", shoulder=f"{side}_shoulder",
                 hip=f"{side}_hip", head="nose")
    pts = {k: pd.DataFrame(metrics._xy(df, n)[keep] * [1, -1] / scale, index=df.frame[keep])
           for k, n in names.items()}
    return pts, times


def pair(name, clock=False):
    """The same frames of the same hold from both models."""
    a, times = load(os.path.join(RES, "landmarks", f"{name}_landmarks.csv.gz"))
    b, _ = load(os.path.join(RES, "landmarks_full", f"{name}_landmarks.csv.gz"), times)
    ix = a["wrist"].index.intersection(b["wrist"].index)
    a, b = ({k: v.loc[ix].to_numpy() for k, v in p.items()} for p in (a, b))
    ok = ~np.isnan(np.hstack([*a.values(), *b.values()])).any(axis=1)
    a, b = ({k: v[ok] for k, v in p.items()} for p in (a, b))
    if clock:
        t = metrics.load_and_clean(os.path.join(RES, "landmarks", f"{name}_landmarks.csv.gz")).set_index("frame").time_s
        t = t.loc[ix[ok]].to_numpy()
        return a, b, t - t[0]
    return a, b


def lean(lower, upper):
    """Angle from vertical in radians, minus its average."""
    v = upper - lower
    q = np.unwrap(np.arctan2(v[:, 0], v[:, 1]))
    return q - q.mean()


def leans(p):
    return lean(p["wrist"], p["shoulder"]), lean(p["shoulder"], p["hip"])


def com_x(p):
    """Sideways position of the upper body center of mass, measured from the wrist."""
    x = {k: v[:, 0] - p["wrist"][:, 0] for k, v in p.items()}
    c = (HEAD * x["head"] + TRUNK * (x["shoulder"] + x["hip"]) / 2
         + UPPER * (x["shoulder"] + x["elbow"]) / 2 + FORE * x["elbow"] / 2) / TOTAL
    return c - c.mean()


def shares(p):
    """Split the sideways sway into the lean at the hands and the change at the shoulder."""
    h = lambda a, b: (p[b][:, 1] - p[a][:, 1]).mean()              # mean height of b over a
    (arm, trunk), head = leans(p), lean(p["shoulder"], p["head"])
    above = h("shoulder", "hip") * TRUNK / 2 / TOTAL
    top = h("shoulder", "head") * HEAD / TOTAL
    low = h("wrist", "shoulder") * (TRUNK + HEAD + .75 * UPPER + .25 * FORE) / TOTAL
    hands = arm * (low + above + top)
    shoulders = (trunk - arm) * (above + top) + (head - trunk) * top
    x = com_x(p)
    v = x.var()
    return dict(share_hands=np.mean(hands * x) / v, share_shoulders=np.mean(shoulders * x) / v,
                explained=1 - np.var(x - hands - shoulders) / v)


def slope_one(arm, trunk):
    """Trunk lean per degree of arm lean, from one model."""
    return float(np.mean(arm * trunk) / np.mean(arm * arm))


def slope_two(a1, t1, a2, t2):
    """The same, with the arm and the trunk from different models."""
    return float((np.mean(a1 * t2) + np.mean(a2 * t1)) / 2 / np.mean(a1 * a2))


def match(a1, t1, a2, t2):
    """How closely the two leans move together, across the two models."""
    r = lambda a, b: np.corrcoef(a, b)[0, 1]
    return float((r(a1, t2) + r(a2, t1)) / 2)


def no_drift(q):
    """Take out a slow, steady lean so only the wobble is left."""
    t = np.arange(len(q))
    return q - np.polyval(np.polyfit(t, q, 1), t)


def intervals(four, block=60, n=2000, seed=0):
    """95% intervals of the match and the slope from resampling one second blocks."""
    rng = np.random.default_rng(seed)
    m, r, s = len(four[0]), [], []
    for _ in range(n):
        start = rng.integers(0, max(m - block, 1), int(np.ceil(m / block)))
        i = (start[:, None] + np.arange(min(block, m))).ravel()[:m]
        c = [v[i] - v[i].mean() for v in four]
        r.append(match(*c))
        if np.mean(c[0] * c[2]) > 0:
            s.append(slope_two(*c))
    return [float(q) for v in (r, s) for q in np.quantile(v, [.025, .975])]


def turn(p, q):
    """Turn a pose by the angles q around the wrist (a perfectly stiff body)."""
    w, c, s = p["wrist"].mean(0), np.cos(q)[:, None], np.sin(q)[:, None]
    out = {}
    for k, v in p.items():
        d = v.mean(0) - w
        out[k] = w + np.hstack([d[0] * c + d[1] * s, -d[0] * s + d[1] * c])
    return out


def stiff_body(a, b, n=500, seed=0):
    """What a perfectly stiff body would give with the same lean and the same tracking error.
    The error is the real difference between the two models, moved to a random time. The lean
    is scaled to the part both models agree on, or the error would be counted twice."""
    rng = np.random.default_rng(seed)
    q1, q2 = leans(a)[0], leans(b)[0]
    q = (q1 + q2) / 2
    body = turn(a, q * np.sqrt(max(np.mean(q1 * q2), 0) / np.mean(q * q)))
    gap = {k: ((a[k] - a[k].mean(0)) - (b[k] - b[k].mean(0))) / np.sqrt(2) for k in a}
    m, out = len(a["wrist"]), []
    for _ in range(n):
        i, j = rng.integers(0, m, 2)
        four = [q for g, s in ((1, i), (-1, j))
                for q in leans({k: body[k] + np.roll(g * gap[k], s, axis=0) for k in body})]
        out.append((match(*four), match(*map(no_drift, four)), slope_one(*four[:2]), slope_two(*four)))
    return np.array(out)


def main():
    rows = []
    for f in sorted(glob.glob(os.path.join(RES, "landmarks", "handstand_*_landmarks.csv.gz"))):
        name = os.path.basename(f).split("_landmarks")[0]
        a, b = pair(name)
        four = (*leans(a), *leans(b))
        wobble = [no_drift(q) for q in four]
        r_lo, r_hi, s_lo, s_hi = intervals(four)
        st = stiff_body(a, b)
        sh = [np.degrees(four[1] - four[0]), np.degrees(four[3] - four[2])]
        rows.append(dict(
            trial=name, frames=len(four[0]), arm_deg=np.degrees(four[0].std()), trunk_deg=np.degrees(four[1].std()),
            shoulder_deg=sh[0].std(), shoulder_agree=np.corrcoef(*sh)[0, 1],
            match=match(*four), match_low=r_lo, match_high=r_hi, stiff_match=np.median(st[:, 0]), stiff_match_low=st[:, 0].min(), stiff_match_high=st[:, 0].max(),
            match_no_drift=match(*wobble), stiff_match_no_drift_low=st[:, 1].min(),
            slope=slope_two(*four), slope_low=s_lo, slope_high=s_hi, slope_no_drift=slope_two(*wobble),
            stiff_slope_one=np.median(st[:, 2]), stiff_slope=np.median(st[:, 3]),
            **shares(a), share_hands_full=shares(b)["share_hands"]))
    d = pd.DataFrame(rows)
    # stayed: both slopes under 0.5 and an interval under 1. partly followed: both over 0.5.
    stayed = (d.slope_high < 1) & (d.slope < .5) & (d.slope_no_drift < .5)
    followed = (d.slope > .5) & (d.slope_no_drift > .5)
    d["trunk"] = np.select([stayed, followed], ["stayed", "partly followed"], "unclear")
    d.round(4).to_csv(os.path.join(RES, "segments.csv"), index=False)
    out = dict(
        match_min=d.match.min(), match_max=d.match.max(), stiff_match_min=d.stiff_match.min(), stiff_match_max=d.stiff_match.max(),
        below_stiff=int((d.match < d.stiff_match_low).sum()), holds=len(d),
        below_stiff_no_drift=int((d.match_no_drift < d.stiff_match_no_drift_low).sum()),
        shoulder_deg_min=d.shoulder_deg.min(), shoulder_deg_max=d.shoulder_deg.max(),
        shoulder_agree_min=d.shoulder_agree.min(), shoulder_agree_max=d.shoulder_agree.max(),
        stayed=int(stayed.sum()), followed=int(followed.sum()), unclear=int((~stayed & ~followed).sum()),
        share_hands_median=d.share_hands.median(), share_hands_over_80=int((d.share_hands > .8).sum()),
        stiff_slope_one_min=d.stiff_slope_one.min(), stiff_slope_one_max=d.stiff_slope_one.max(),
        stiff_slope_min=d.stiff_slope.min(), stiff_slope_max=d.stiff_slope.max())
    json.dump({k: round(float(v), 4) for k, v in out.items()}, open(os.path.join(RES, "segments.json"), "w"), indent=2)
    pd.set_option("display.width", 230); pd.set_option("display.max_columns", 40)
    print(d.round(2).to_string(index=False)); print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
