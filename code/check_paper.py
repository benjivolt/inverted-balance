#!/usr/bin/env python3
"""
check_paper.py - does the paper say what the results say?

Builds each sentence piece that has a number from the results files and looks for it
in paper/main.tex. Also checks citations, figure files and labels.

    python code/check_paper.py
"""
import json
import os
import re
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")


def table_rows():
    t = pd.read_csv(os.path.join(RES, "scores_handstand.csv"))
    hold = pd.read_csv(os.path.join(RES, "tracking.csv")).set_index("clip").hold_s
    return [f"{r.trial.replace('handstand_', 'HS')} & {hold[r.trial]:.1f} & {r.stability_raw:.3f} & "
            f"{r.correctness_raw_deg:.1f} & {r.fatigue_raw:.2f} & {r.HQS_full_B3:.1f} \\\\" for r in t.itertuples()]


def claims(s, y):
    q, f, m, o = s["hqs"], s["fatigue_ratio"], s["rank_match"], s["other_model"]
    rules, w, pl = s["other_hold_rules"], s["other_weights"].values(), s["planche"]
    p1, p2 = pl["tuckplanche_01"], pl["tuckplanche_02"]
    gap = lambda p: abs(p["shoulder"][0] - p["shoulder"][1])
    leg = s["sway_without_and_with_legs"]["handstand_09"]
    return [
        f"came out as {s['angles_without_frame_shape_fix']['shoulder_deg']} degrees instead of {s['shoulder']['mean']}",
        f"sway came out {leg[2]} times larger",
        f"clips are {s['clip_s'][0]} to {s['clip_s'][1]} seconds long",
        f"average visibility of {s['shoulder_vis']:.2f}", f"ankles only had {s['ankle_vis']:.2f}",
        f"from {s['hold_s']['min']} to {s['hold_s']['max']} seconds, with an average of {s['hold_s']['mean']} seconds",
        f"{s['elbow']['spread']} degrees for the elbow and {s['shoulder']['spread']} degrees for the shoulder",
        f"elbow angle was {s['elbow']['mean']} degrees", f"shoulder angle was {s['shoulder']['mean']} degrees",
        f"body line was {s['body_line_mean']} degrees",
        f"from {q['min']:.0f} to {q['max']}, with an average of {q['mean']}",
        f"Only {f['above_1']} of the {s['handstands']} holds", f"middle value was {f['median']:.2f}",
        f"with a ratio of {f['handstand_05']}",
        f"HQS ($\\rho = {m['motion_vs_score']:.2f}$)", f"closer ($\\rho = {m['shape_vs_score']:.2f}$)",
        f"got a score of {o['hqs']['handstand_02'][0]}",
        f"from {min(w):.2f} to {max(w):.2f}",
        f"was {rules['15 degrees, 0.5 s cut']:.2f} and {rules['25 degrees, 0.5 s cut']:.2f}",
        f"dropped to {rules['20 degrees, 0 s cut']:.2f}",
        f"changed more ($\\rho = {o['rank_match']:.2f}$)",
        f"fell from {o['hqs']['handstand_09'][0]} to {o['hqs']['handstand_09'][1]}",
        f"changed by {o['elbow_gap']} degrees",
        f"sway of {p1['sway_rms'][0]:.3f} and {p2['sway_rms'][0]:.3f}",
        f"{gap(p1):.1f} and {gap(p2):.1f} degrees apart",
        *table_rows(), *yoga_claims(y),
    ]


def yoga_claims(y):
    a, b, p = y["auc_interval_by_clip"], y["auc_interval_by_pose"], y["auc_parts"]
    lo, hi = y["auc_all_weights"]
    return [
        f"{y['clips_marked']} clips.", f"{y['clips']} clips, with {y['correct_clips']} correct and {y['clips'] - y['correct_clips']} incorrect",
        f"AUC of {y['auc']:.2f} (95\\% interval from {a[0]:.2f} to {a[1]:.2f})",
        f"higher in all {y['poses']} poses",
        f"average gap was {y['mean_gap']} points", f"It went from {a[0]:.2f} to {a[1]:.2f}",
        f"interval from {b[0]:.2f} to {b[1]:.2f}",
        f"form had an AUC of {p['form']:.2f}, fatigue had {p['fatigue']:.2f}, and sway had {p['sway']:.2f}",
        f"had an AUC of {y['auc_motion_only']:.2f}", f"between {lo:.2f} and {hi:.2f}",
        f"dropped to {y['auc_steadiest_4s']:.2f}",
        f"In {y['steadiest_4s_outside_pose']} of the {y['clips_marked']} yoga clips",
        f"only the {y['side_clips']} clips from the side, the AUC was {y['auc_side_views']:.2f}",
        f"For every limit from 25% to 99%, the AUC is between {y['auc_cutoff_25_to_99_pct'][0]:.2f} and {y['auc_cutoff_25_to_99_pct'][1]:.2f}".replace("%", "\\%"),
        f"gives {y['clips_any_tracking']} clips, and the AUC drops to {y['auc_any_tracking']:.2f}",
        f"added back in, it is {y['auc_with_lying_pose']:.2f}",
    ]


def main():
    s = json.load(open(os.path.join(RES, "paper_stats.json")))
    y = json.load(open(os.path.join(RES, "yoga", "yoga_results.json")))
    tex = open(os.path.join(ROOT, "paper", "main.tex")).read()
    bib = open(os.path.join(ROOT, "paper", "references.bib")).read()
    flat, bad = re.sub(r"\s+", " ", tex), []
    todo = claims(s, y)
    bad += [f"not in the paper: {c}" for c in todo if c not in flat]
    cited = {k.strip() for g in re.findall(r"\\cite\{([^}]+)\}", tex) for k in g.split(",")}
    listed = set(re.findall(r"@\w+\{([^,\s]+),", bib))
    bad += [f"citation problem: {k}" for k in cited ^ listed]
    labels, refs = set(re.findall(r"\\label\{([^}]+)\}", tex)), set(re.findall(r"\\ref\{([^}]+)\}", tex))
    bad += [f"label problem: {k}" for k in {r for r in labels ^ refs if not r.startswith("eq:")}]
    for g in re.findall(r"\\includegraphics\[[^]]*\]\{([^}]+)\}", tex):
        if not any(os.path.exists(os.path.join(ROOT, "figures", g + e)) for e in (".pdf", ".jpg")):
            bad.append(f"missing figure: {g}")
    print("\n".join(bad) if bad else f"{len(todo)} numbers, {len(cited)} citations and {len(refs)} labels all match")
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
