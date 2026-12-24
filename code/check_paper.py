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


def score_claims():
    """The text about single handstands, checked against the score of every hold."""
    t = pd.read_csv(os.path.join(RES, "scores_handstand.csv"))
    t.index = t.trial.str.replace("handstand_", "HS")
    hold = pd.read_csv(os.path.join(RES, "tracking.csv")).set_index("clip").hold_s[t.trial].to_numpy()
    raw, hqs = t[["stability_raw", "correctness_raw_deg", "fatigue_raw"]], t.HQS_full_B3
    assert len(t) == 9 and (hqs.round(1) >= 74).sum() == 7
    assert hqs.idxmax() == "HS07" and t.index[hold.argmin()] == "HS07" and raw.correctness_raw_deg.idxmin() == "HS07"
    assert (raw.idxmax() == "HS05").all() and hqs.idxmin() == "HS05"
    assert hqs.nsmallest(2).index[1] == "HS10" and raw.stability_raw.nlargest(2).index[1] == "HS10"
    f = raw.fatigue_raw
    assert sorted(f.index[f > 1]) == ["HS05", "HS08", "HS09"] and (f < 1).sum() == 6
    best, late, last = raw.loc["HS07"], raw.loc["HS10"], raw.loc["HS05"]
    return [
        f"highest score, {hqs['HS07']:.1f}", f"smallest form error, {best.correctness_raw_deg:.1f} degrees, and a small sway of {best.stability_raw:.3f}",
        f"second to last with {hqs['HS10']:.1f}", f"a lot of sway ({late.stability_raw:.3f})", f"HS05 was last with {hqs['HS05']:.0f}",
        f"Its sway was {last.stability_raw:.3f}, its form error was {last.correctness_raw_deg:.1f} degrees, and its fatigue ratio was {last.fatigue_raw:.2f}",
        f"HS08 had {f['HS08']:.2f} and HS09 had {f['HS09']:.2f}", f"at the end was {f['HS05']:.2f} times larger",
    ]


def segment_claims():
    g = json.load(open(os.path.join(RES, "segments.json")))
    d = pd.read_csv(os.path.join(RES, "segments.csv")).set_index("trial")
    stay, part = d[d.trunk == "stayed"], d[d.trunk == "partly followed"]
    names = [t.replace("handstand_", "HS") for t in stay.index]
    assert d.index[d.match >= d.stiff_match_low].tolist() == ["handstand_01"]
    assert (stay.slope_high < 1).all() and d.index[d.share_hands <= .8].tolist() == ["handstand_08"]
    assert part.index.tolist() == ["handstand_03", "handstand_05"] and (part.match_high > part.stiff_match_low).all()
    assert d.index[(d.match < d.stiff_match_low) & (d.match_no_drift >= d.stiff_match_no_drift_low)].tolist() == ["handstand_10"]
    assert int((d.share_hands > 1.05).sum()) == 5 and len(stay) == 5
    return [
        f"went from ${g['match_min']:.2f}$ to {g['match_max']:.2f}, while a typical stiff body with the same error would give {g['stiff_match_min']:.2f} to {g['stiff_match_max']:.2f}",
        f"changed by {g['shoulder_deg_min']:.1f} to {g['shoulder_deg_max']:.1f} degrees", f"moving by {g['shoulder_deg_min']:.1f} to {g['shoulder_deg_max']:.1f} degrees",
        f"correlation from {g['shoulder_agree_min']:.2f} to {g['shoulder_agree_max']:.2f}",
        f"{int(g['below_stiff_no_drift'])} of the {int(g['below_stiff'])} holds were still below",
        f"five of the holds ({', '.join(names[:-1])}, and {names[-1]})", f"between ${stay.slope.min():.2f}$ and {stay.slope.max():.2f}",
        f"slope was {part.slope['handstand_03']:.2f} and {part.slope['handstand_05']:.2f}",
        f"where it was {d.share_hands['handstand_08'] * 100:.0f}\\%", f"HS01 drops to {d.share_hands_full['handstand_01'] * 100:.0f}\\%",
    ]


def claims(s, y):
    q, f, m, o = s["hqs"], s["fatigue_ratio"], s["rank_match"], s["other_model"]
    rules, w, pl = s["other_hold_rules"], s["other_weights"].values(), s["planche"]
    p1, p2 = pl["tuckplanche_01"], pl["tuckplanche_02"]
    gap = lambda p: abs(p["shoulder"][0] - p["shoulder"][1])
    leg = s["sway_without_and_with_legs"]["handstand_09"]
    return [
        f"came out as {s['angles_without_frame_shape_fix']['shoulder_deg']} degrees instead of {s['shoulder']['mean']}",
        f"sway came out {leg[2]} times larger",
        f"from {s['hold_s']['min']} to {s['hold_s']['max']} seconds, with an average of {s['hold_s']['mean']} seconds",
        f"elbow angle was {s['elbow']['mean']} degrees", f"shoulder angle was {s['shoulder']['mean']} degrees",
        f"body line was {s['body_line_mean']} degrees",
        f"from {q['min']:.0f} to {q['max']}, with an average of {q['mean']}",
        f"Only {['zero', 'one', 'two', 'three', 'four'][f['above_1']]} holds", f"middle value of the fatigue ratio was {f['median']:.2f}",
        f"HQS ($\\rho = {m['motion_vs_score']:.2f}$)", f"closer ($\\rho = {m['shape_vs_score']:.2f}$)",
        
        f"from {min(w):.2f} to {max(w):.2f}",
        f"dropped to {rules['20 degrees, 0 s cut']:.2f}",
        f"changed more ($\\rho = {o['rank_match']:.2f}$)",
        f"fell from {o['hqs']['handstand_09'][0]} to {o['hqs']['handstand_09'][1]}",
        f"changed by {o['elbow_gap']} degrees",
        f"sway of {p1['sway_rms'][0]:.3f} and {p2['sway_rms'][0]:.3f}",
        f"{gap(p1):.1f} and {gap(p2):.1f} degrees apart",
        *score_claims(), *yoga_claims(y), *segment_claims(),
    ]


def yoga_claims(y):
    a, b, p = y["auc_interval_by_clip"], y["auc_interval_by_pose"], y["auc_parts"]
    lo, hi = y["auc_all_weights"]
    return [
        f"{y['clips_marked']} clips.", f"{y['clips']} clips, with {y['correct_clips']} correct and {y['clips'] - y['correct_clips']} incorrect",
        f"AUC of {y['auc']:.2f} (95\\% interval from {a[0]:.2f} to {a[1]:.2f})",
        f"higher average score in all {y['poses']} poses",
        f"average gap was {y['mean_gap']} points", f"interval went from {a[0]:.2f} to {a[1]:.2f}",
        f"interval from {b[0]:.2f} to {b[1]:.2f}",
        f"form had an AUC of {p['form']:.2f}, fatigue had {p['fatigue']:.2f}, and sway had {p['sway']:.2f}",
        f"had an AUC of {y['auc_motion_only']:.2f}", f"between {lo:.2f} and {hi:.2f}",
        f"dropped to {y['auc_steadiest_4s']:.2f}",
        f"In {y['steadiest_4s_outside_pose']} of the {y['clips_marked']} yoga clips",
        f"only the {y['side_clips']} clips from the side, the AUC was {y['auc_side_views']:.2f}",
        f"For every tracking limit from 25% to 99%, the AUC is between {y['auc_cutoff_25_to_99_pct'][0]:.2f} and {y['auc_cutoff_25_to_99_pct'][1]:.2f}".replace("%", "\\%"),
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
