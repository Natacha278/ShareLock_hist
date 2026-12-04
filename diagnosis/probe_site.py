#!/usr/bin/env python
"""
HOSPITAL PROBE: how well does each representation identify the TCGA tissue source site (the hospital, barcode
characters 6-7), WITHIN one TCGA project? A high score means a report-slide objective can match pairs by hospital
instead of by diagnosis.

Representations probed (each optional):
  text      TF-IDF (1-2 grams) of the report texts stored in --txt-feats ('texts'), digits and barcodes removed
  report    the frozen report embeddings of --txt-feats ('features', or 'features_sentmean' with --txt-view)
  slide     slide vectors from one or more --slide-feats caches (train_slide_sharelock.py / pretrain_slide_aggregator.py)

Protocol: per project, sites with at least --min-per-site slides; stratified --folds-fold cross-validation of a
logistic regression (standardised features for embeddings); balanced accuracy against chance (1 / number of sites)
and accuracy against the majority site. A row per project and representation, plus a slide-weighted mean.

  python probe_site.py --txt-feats $TXT --slide-feats $SCRATCH/slide_feats/mean_uni2h_small.pt --out probe_site.csv
"""
import argparse
import csv
import re

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def site_of(barcode):
    return barcode[5:7] if barcode.startswith("TCGA-") else ""


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--txt-feats", required=True, help="tcga_reports_<model>.pt (extract_report_features.py)")
    p.add_argument("--txt-view", choices=["full", "sentmean"], default="full")
    p.add_argument("--slide-feats", nargs="*", default=[], help="slide-vector caches (--save-slide-feats / --export)")
    p.add_argument("--min-per-site", type=int, default=15)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--C", type=float, default=1.0, help="logistic regression C for embeddings (TF-IDF uses 10)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="probe_site.csv")
    args = p.parse_args()

    t = torch.load(args.txt_feats, map_location="cpu")
    ids = list(t["slide_ids"])
    barcodes = list(t.get("barcodes") or [s[:12] for s in ids])
    projects = [str(x).replace("TCGA-", "") for x in (t.get("projects") or [""] * len(ids))]
    texts = list(t.get("texts") or [])
    key = "features_sentmean" if args.txt_view == "sentmean" and "features_sentmean" in t else "features"
    rep = t[key].float().numpy()
    sites = np.array([site_of(b) for b in barcodes])
    reps = {}
    if texts and any(len(str(x)) > 20 for x in texts):
        reps["text"] = "tfidf"
    reps[f"report:{key}"] = rep
    for pth in args.slide_feats:
        d = torch.load(pth, map_location="cpu")
        row = {s: i for i, s in enumerate(d["slide_ids"])}
        F_ = d["features"].float().numpy()
        X = np.full((len(ids), F_.shape[1]), np.nan, dtype=np.float32)
        for i, s in enumerate(ids):
            if s in row:
                X[i] = F_[row[s]]
        reps[f"slide:{d.get('meta', {}).get('embed', pth)}"] = X
        print(f"{pth}: {int(np.isfinite(X[:, 0]).sum()):,} of {len(ids):,} report slides have a vector")

    clean = lambda s: re.sub(r"\d", " ", re.sub(r"TCGA-\w\w-\w{4}", " ", str(s)))
    rows = []
    for proj in sorted(set(projects)):
        idx_p = np.array([i for i, pj in enumerate(projects) if pj == proj and sites[i]])
        if len(idx_p) == 0:
            continue
        vals, cnt = np.unique(sites[idx_p], return_counts=True)
        keep = set(vals[cnt >= args.min_per_site])
        if len(keep) < 2:
            continue
        for name, X in reps.items():
            idx = np.array([i for i in idx_p if sites[i] in keep])
            if not isinstance(X, str):
                idx = idx[np.isfinite(X[idx, 0])]
            y = sites[idx]
            vals_k, cnt_k = np.unique(y, return_counts=True)
            if len(vals_k) < 2 or cnt_k.min() < args.folds:
                continue
            cv = StratifiedKFold(args.folds, shuffle=True, random_state=args.seed)
            if isinstance(X, str):                                     # TF-IDF of the texts
                docs = [clean(texts[i]) for i in idx]
                clf = make_pipeline(TfidfVectorizer(min_df=3, ngram_range=(1, 2), sublinear_tf=True,
                                                    max_features=50000), LogisticRegression(max_iter=3000, C=10))
                pred = cross_val_predict(clf, docs, y, cv=cv)
            else:
                clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=args.C))
                pred = cross_val_predict(clf, X[idx], y, cv=cv)
            rows.append({"project": proj, "representation": name, "n": len(idx), "sites": len(vals_k),
                         "acc": accuracy_score(y, pred), "bacc": balanced_accuracy_score(y, pred),
                         "majority_acc": cnt_k.max() / len(idx), "chance_bacc": 1 / len(vals_k)})
    if not rows:
        raise SystemExit("no project has two sites with enough slides")
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{'project':10s} {'representation':32s} {'n':>5s} {'sites':>5s} {'bacc':>6s} {'chance':>6s} {'acc':>6s} {'major.':>6s}")
    for r in rows:
        print(f"{r['project']:10s} {r['representation'][:32]:32s} {r['n']:5d} {r['sites']:5d} {r['bacc']:6.3f} "
              f"{r['chance_bacc']:6.3f} {r['acc']:6.3f} {r['majority_acc']:6.3f}")
    print("\nslide-weighted mean over projects:")
    for name in reps:
        rr = [r for r in rows if r["representation"] == name]
        if rr:
            n = np.array([r["n"] for r in rr])
            f = lambda k: float(np.sum(n * np.array([r[k] for r in rr])) / n.sum())
            print(f"  {name[:40]:40s} bacc {f('bacc'):.3f}  (chance {f('chance_bacc'):.3f})  acc {f('acc'):.3f}  "
                  f"(majority {f('majority_acc'):.3f})  over {len(rr)} projects, {n.sum():,} slides")
    print(f"written: {args.out}")


if __name__ == "__main__":
    main()