"""Evaluate the pipeline on a labeled set and (optionally) fit undertone thresholds.

CSV columns:
  path          image path (relative to --root)
  undertone     cool|neutral|warm|olive          (optional)
  fitzpatrick   1-6                              (optional; or a Monk-scale value mapped to 1-6)
  ref_bbox      'x,y,w,h' normalized             (optional; enables paper calibration)
  subject_id    any string                       (optional; for cross-device consistency)

Usage:  python -m scripts.evaluate labels.csv --root photos/ --fit --out report.json
"""
import argparse, csv, json, os, itertools
from collections import defaultdict
import numpy as np
from app import colorscience as cs

CLASSES = ["cool", "neutral", "warm", "olive"]
FITZ = {"I-II": 1.5, "II": 2, "III": 3, "IV": 4, "V": 5, "VI": 6}


def run(rows, root):
    from app.pipeline import analyze, PipelineError
    recs, failed = [], 0
    for r in rows:
        try:
            with open(os.path.join(root, r["path"]), "rb") as f:
                res, _ = analyze(f.read(), r.get("ref_bbox") or None)
            recs.append({**r, "res": res})
        except (PipelineError, OSError) as e:
            failed += 1; print(f"skip {r['path']}: {e}")
    return recs, failed


def macro_f1(y, p):
    f = []
    for c in CLASSES:
        tp = sum(a == b == c for a, b in zip(y, p)); fp = sum(b == c and a != c for a, b in zip(y, p))
        fn = sum(a == c and b != c for a, b in zip(y, p))
        if tp + fn: f.append(2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f)) if f else 0.0


def confusion(y, p):
    m = {a: {b: 0 for b in CLASSES} for a in CLASSES}
    for a, b in zip(y, p): m[a][b] += 1
    return m


def undertone_report(recs):
    sub = [r for r in recs if r.get("undertone") in CLASSES]
    if not sub: return None
    y = [r["undertone"] for r in sub]; p = [r["res"]["undertone"] for r in sub]
    return {"n": len(sub), "accuracy": float(np.mean([a == b for a, b in zip(y, p)])),
            "macro_f1": macro_f1(y, p), "confusion": confusion(y, p)}


def fitz_report(recs):
    sub = [r for r in recs if r.get("fitzpatrick") and r["res"]["depth_reliable"]]
    if not sub: return None
    err = np.array([abs(FITZ[r["res"]["fitzpatrick_estimate"]] - float(r["fitzpatrick"])) for r in sub])
    return {"n": len(sub), "mae_types": float(err.mean()), "within_1": float((err <= 1).mean())}


def consistency(recs):
    g = defaultdict(list)
    for r in recs:
        if r.get("subject_id"):
            l = r["res"]["lab"]; g[r["subject_id"]].append([l["L"], l["a"], l["b"]])
    de = []
    for v in g.values():
        if len(v) >= 2:
            v = np.array(v); de += list(np.linalg.norm(v - v.mean(0), axis=1))  # CIE76 to subject mean
    return {"n_images": len(de), "mean_dE76": float(np.mean(de)), "p95_dE76": float(np.percentile(de, 95))} if de else None


def fit_thresholds(recs):
    sub = [r for r in recs if r.get("undertone") in CLASSES]
    if len(sub) < 30: print("fit: need >=30 labeled images; skipping"); return None
    ab = [(r["res"]["lab"]["a"], r["res"]["lab"]["b"]) for r in sub]; y = [r["undertone"] for r in sub]
    best = (-1, None)
    for c, w, o in itertools.product(np.arange(35, 62, 0.5), np.arange(45, 75, 0.5), [4, 6, 8, 10, 12, 14]):
        if w <= c: continue
        f = macro_f1(y, [cs.undertone(a, b, c, w, o)[0] for a, b in ab])
        if f > best[0]: best = (f, {"HUE_COOL_MAX": float(c), "HUE_WARM_MIN": float(w), "OLIVE_A_MAX": float(o)})
    print("WARNING: fitted and scored on the same data -> optimistic. Hold out a test split.")
    return {"macro_f1_in_sample": best[0], **best[1]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("csv"); ap.add_argument("--root", default=".")
    ap.add_argument("--fit", action="store_true"); ap.add_argument("--out")
    a = ap.parse_args()
    rows = list(csv.DictReader(open(a.csv)))
    recs, failed = run(rows, a.root)
    report = {"processed": len(recs), "failed": failed, "undertone": undertone_report(recs),
              "fitzpatrick_paper_only": fitz_report(recs), "cross_image_consistency": consistency(recs),
              "by_calibration_mode": {m: undertone_report([r for r in recs if r["res"]["calibration"]["mode"] == m])
                                      for m in {r["res"]["calibration"]["mode"] for r in recs}}}
    if a.fit: report["fitted_thresholds"] = fit_thresholds(recs)
    print(json.dumps(report, indent=2))
    if a.out: json.dump(report, open(a.out, "w"), indent=2)
