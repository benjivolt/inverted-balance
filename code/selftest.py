#!/usr/bin/env python3
"""
selftest.py - checks the measuring code against answers that are known in advance.

    python code/selftest.py      (no videos needed)
"""
import os
import sys
import tempfile

import numpy as np
import pandas as pd

import metrics
import score
import yoga_eval

FAILS = []
W, H = 1080, 1920


def check(ok, what):
    print(("PASS  " if ok else "FAIL  ") + what)
    if not ok:
        FAILS.append(what)


def person(n=300, shake=0.0, seed=0, start=60, end=240):
    """A made up handstand in pixels: arms straight, body on a 10 degree lean.
    Before `start` and after `end` the body is folded over."""
    rng = np.random.RandomState(seed)
    lean = np.radians(np.where((np.arange(n) >= start) & (np.arange(n) < end), 10.0, 70.0))
    move = rng.randn(n) * shake
    wrist = np.c_[np.full(n, 500.0), np.full(n, 1700.0)]
    shoulder = wrist + np.c_[move, np.full(n, -500.0)]
    elbow = (wrist + shoulder) / 2
    hip = shoulder + 450 * np.c_[np.sin(lean), -np.cos(lean)]
    pts = {"nose": shoulder + [-80, 60], "shoulder": shoulder, "elbow": elbow, "wrist": wrist, "hip": hip}
    d = {"frame": np.arange(n), "time_s": np.arange(n) / 60, "width": W, "height": H}
    for name in metrics.LANDMARK_NAMES:
        key = name.replace("left_", "").replace("right_", "")
        p = pts.get(key, hip)
        d[name + "_x"], d[name + "_y"] = p[:, 0] / W, p[:, 1] / H
        d[name + "_vis"] = 0.9 if key in pts else 0.1
    return pd.DataFrame(d)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        def run(name, df):
            f = os.path.join(tmp, name + "_landmarks.csv")
            df.to_csv(f, index=False)
            return metrics.analyze(f, tmp)

        s = run("still", person())
        check(abs(s["elbow_mean_deg"] - 180) < 0.5, "straight arm gives 180 degrees")
        check(abs(s["shoulder_mean_deg"] - 170) < 0.1, "10 degree lean gives a 170 degree shoulder")
        check(abs(s["body_lean_mean_deg"] - 10) < 0.1, "body line gives 10 degrees in a tall frame")
        check(abs(s["hold_start_s"] - 1.5) < 0.05 and abs(s["hold_end_s"] - 3.5) < 0.05,
              "hold is found, with half a second cut from each end")
        check(s["sway_rms"] < 1e-9, "a body that does not move has no sway")

        s1, s2 = run("a", person(shake=5, seed=1)), run("b", person(shake=10, seed=1))
        check(abs(s2["sway_rms"] / s1["sway_rms"] - 2) < 1e-6, "twice the movement gives twice the sway")

        d = person(shake=5, seed=1)
        d.loc[100:200, [c for c in d if "knee" in c and c.endswith("_vis")]] = 0.9
        check(abs(run("legs", d)["sway_rms"] - s1["sway_rms"]) < 1e-12, "legs coming and going do not change the sway")

        far = person(shake=5, seed=1)
        for c in far:
            if c.endswith(("_x", "_y")):
                far[c] = .25 + far[c] / 2
        check(abs(run("far", far)["sway_rms"] - s1["sway_rms"]) < 1e-9, "a camera twice as far gives the same sway")

        trials = score.load_trials([os.path.join(tmp, n + "_summary.json") for n in ("still", "a", "b")])
        t, _ = score.build_scores(trials)
        check(t.HQS_full_B3.between(0, 100).all(), "scores stay between 0 and 100")
        check(t.trial.iloc[-1] == "b", "the hold that moves most gets the lowest score")

    check(score._minmax_invert([1, 2, 3]).tolist() == [1, .5, 0], "lowest value gets 1 and highest gets 0")
    check(yoga_eval.auc([3, 4, 1, 2], [1, 1, 0, 0]) == 1, "AUC is 1 when every correct clip is higher")
    check(yoga_eval.auc([1, 1, 1, 1], [1, 1, 0, 0]) == .5, "AUC is 0.5 when all scores are the same")
    check(abs(sum(w for _, w in metrics.SEGMENTS) - .678) < 1e-9, "head, trunk and arms are 67.8% of body mass")
    print("\nall checks passed" if not FAILS else f"\n{len(FAILS)} failed")
    sys.exit(bool(FAILS))


if __name__ == "__main__":
    main()
