# Conner Ward via Opus 5.5 2026
"""Baseline reproduction + candidate comparison for the junk model (no test-split tuning).

Steps (all on human labels only, read from COPIES):
  1. pick the pre-registered TEST folders (common.pick_test_folders; no metric consulted)
  2. B1 = June recipe with its own random stratified 5-fold CV (reproduces the ~98/74)
  3. every candidate recipe: GroupKFold(5) by album folder on DEV only -> OOF metrics
  4. writes experiments.json + dev_oof.npz (OOF scores per recipe) into --work

    python scripts/junk_model/experiment.py --work /path/to/copies
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")   # multi-threaded OpenMP HGB hung on this machine

import argparse
import time
from pathlib import Path

import numpy as np

from common import (SEED, Data, HGBMeta, HGBPCA, LREmb, LREmbMeta, Stack, dump,
                    pick_test_folders, point_metrics, prior_precision)


def by_source(d, idx, p, t=0.7):
    out = {}
    for s in ("delete", "keep", "bucket"):
        m = d.src[idx] == s
        if m.any():
            out[s] = {"n": int(m.sum()), "flagged_junk@t": round(float((p[m] >= t).mean()), 4)}
    return out


def grouped_oof(d, idx, recipe, k=5):
    from sklearn.model_selection import GroupKFold
    y = d.y[idx]
    oof = np.zeros(len(idx))
    for tr, va in GroupKFold(k).split(idx, y, d.folder[idx]):
        oof[va] = recipe.fit(d, idx[tr], y[tr]).predict(d, idx[va])
    return oof


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    work = Path(a.work)
    d = Data(work)
    test_f, seed_used = pick_test_folders(d)
    lab = d.lab
    is_test = np.isin(d.folder[lab], test_f)
    dev, test = lab[~is_test], lab[is_test]
    res = {"split": {"rule_seed": seed_used, "n_test_folders": len(test_f),
                     "n_dev_folders": len(set(d.folder[dev])),
                     "dev": {"n": len(dev), "pos": int(d.y[dev].sum())},
                     "test": {"n": len(test), "pos": int(d.y[test].sum()),
                              "keep": int((d.src[test] == "keep").sum()),
                              "bucket": int((d.src[test] == "bucket").sum())}},
           "label_counts": {s: int((d.src == s).sum()) for s in ("delete", "keep", "bucket")},
           "n_unlabeled": int(len(d.unl))}
    print(res["split"], res["label_counts"])

    # B1: the June recipe's own (random, ungrouped, all labels) CV — reproduction only
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.linear_model import LogisticRegression
    clf = LogisticRegression(max_iter=3000, C=1.0, class_weight="balanced")
    p = cross_val_predict(clf, d.E[lab], d.y[lab], cv=StratifiedKFold(5, shuffle=True, random_state=0),
                          method="predict_proba")[:, 1]
    res["B1_june_recipe_random_cv_all_labels"] = point_metrics(d.y[lab], p) | {"by_source": by_source(d, lab, p)}
    # B0: the stored June model scored on all labels it was (mostly) trained on — in-sample
    p0 = d.old_score(lab)
    res["B0_stored_model_in_sample"] = point_metrics(d.y[lab], p0) | {"by_source": by_source(d, lab, p0)}
    print("B1", res["B1_june_recipe_random_cv_all_labels"])
    print("B0", res["B0_stored_model_in_sample"])

    from common import GROUPS, KNN, Avg, LREmbCols, recall_at_fpr
    allg = list(GROUPS)
    recipes = [
        LREmb(1.0),                                # == June recipe (baseline)
        LREmb(0.3), LREmb(3.0), LREmb(10.0),
        LREmbMeta(1.0), LREmbMeta(3.0),
        HGBMeta(), HGBPCA(64),
        Stack(1.0), Stack(3.0), Stack(1.0, max_iter=150), Stack(1.0, max_leaf_nodes=7),
        LREmb(1.0, pu_n=5000, pu_w=0.05), LREmb(1.0, pu_n=5000, pu_w=0.2),
        LREmb(1.0, pu_n=20000, pu_w=0.05),
        # round 2: ablations (one group at a time on top of the embedding), splines, kNN, blends
        *[LREmbCols([g]) for g in allg],
        LREmbCols([], concepts=True),
        LREmbCols(allg), LREmbCols(allg, concepts=True),
        LREmbCols(allg, spline=True), LREmbCols(allg, spline=True, C=0.3),
        LREmbCols(allg, spline=True, concepts=True),
        KNN(15), KNN(50),
        Avg(LREmbCols(allg, spline=True), Stack(1.0, max_leaf_nodes=7)),
        Avg(LREmbCols(allg, spline=True), KNN(15)),
        # round 3: blends with the concept-spline LR
        Avg(LREmbCols(allg, spline=True, concepts=True), Stack(1.0, max_leaf_nodes=7)),
        Avg(LREmbCols(allg, spline=True, concepts=True), Stack(1.0, max_leaf_nodes=7), LREmb(3.0)),
        Avg(LREmbCols(allg, spline=True), Stack(1.0, max_leaf_nodes=7), LREmb(3.0)),
    ]
    if a.only:
        recipes = [r for r in recipes if a.only in r.name]
    oofs = {}
    rows = []
    y = d.y[dev]
    for r in recipes:
        t0 = time.time()
        oof = grouped_oof(d, dev, r)
        oofs[r.name] = oof
        m = point_metrics(y, oof)
        m["by_source"] = by_source(d, dev, oof)
        m["R@FPR5"] = recall_at_fpr(y, oof, 0.05); m["R@FPR10"] = recall_at_fpr(y, oof, 0.10)
        # FPR measured on the quasi-random Evaluate-sample negatives only
        mb = d.src[dev] == "bucket"
        fpr_b = float((oof[mb] >= 0.7).mean())
        m["fpr_bucket_negs"] = fpr_b
        m["prior_prec"] = {str(pi): round(prior_precision(m["R@t"], fpr_b, pi), 3) for pi in (0.05, 0.1, 0.2)}
        m["secs"] = round(time.time() - t0, 1)
        rows.append((r.name, m))
        print(f"{r.name:40s} AP {m['AP']:.4f} AUC {m['AUC']:.4f} P {m['P@t']:.4f} R {m['R@t']:.4f} "
              f"FPR {m['FPR@t']:.3f} R@F5 {m['R@FPR5']:.3f} R@F10 {m['R@FPR10']:.3f} fpr_bucket {fpr_b:.3f} ({m['secs']}s)", flush=True)
    res["dev_grouped_cv"] = dict(rows)
    dump(res, work / ("experiments.json" if not a.only else f"experiments_{a.only}.json"))
    np.savez(work / "dev_oof.npz", dev=dev, **{k: v for k, v in oofs.items()})


if __name__ == "__main__":
    main()
