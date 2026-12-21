# Conner Ward via Opus 5.5 2026
"""Final held-out check, error analysis, junk_model_v2 and the active-learning queue.

The candidate was chosen on DEV grouped CV only (experiment.py). This script:
  1. fits baseline (June recipe) and v2 on DEV, scores the untouched TEST folders once,
     cluster-bootstrap CIs + a paired bootstrap of the AUC/AP difference
  2. secondary view: GroupKFold(5) by folder over ALL labels -> OOF scores (error analysis)
  3. fits v2 on ALL labels -> scores the corpus, counts predictions at operating points
  4. writes junk_model_v2.npz, junk_pred_v2.json, errors.json, junk_label_queue.json, final.json
     into --work (scratch; these hold paths and are never committed)

    python scripts/junk_model/final.py --work /path/to/copies
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np

from common import (GROUPS, SEED, THRESH, Avg, Data, LREmb, LREmbCols, Stack, boot_ci, dump,
                    pick_test_folders, point_metrics, prior_precision, recall_at_fpr,
                    thresh_for_precision)


def baseline():
    return LREmb(1.0)                                     # the June recipe


def v2():
    return Avg(LREmbCols(list(GROUPS), spline=True, concepts=True), Stack(1.0, max_leaf_nodes=7))


def item_id(p: str) -> str:
    return hashlib.sha1(p.encode()).hexdigest()[:12]


def paired_diff(y, pa, pb, clusters, B=1000):
    from sklearn.metrics import average_precision_score, roc_auc_score
    rng = np.random.default_rng(SEED)
    uc, inv = np.unique(clusters, return_inverse=True)
    members = [np.where(inv == k)[0] for k in range(len(uc))]
    out = {"dAUC": [], "dAP": [], "dR@FPR5": []}
    for _ in range(B):
        ii = np.concatenate([members[k] for k in rng.integers(0, len(uc), len(uc))])
        if y[ii].sum() in (0, len(ii)):
            continue
        out["dAUC"].append(roc_auc_score(y[ii], pb[ii]) - roc_auc_score(y[ii], pa[ii]))
        out["dAP"].append(average_precision_score(y[ii], pb[ii]) - average_precision_score(y[ii], pa[ii]))
        out["dR@FPR5"].append(recall_at_fpr(y[ii], pb[ii]) - recall_at_fpr(y[ii], pa[ii]))
    return {k: [round(float(np.mean(v)), 4), round(float(np.percentile(v, 2.5)), 4),
                round(float(np.percentile(v, 97.5)), 4)] for k, v in out.items()}


def tags(d, i, cz):
    f = dict(zip(d.fnames, d.F[i]))
    t = []
    top = d.cnames[int(np.argmax(cz[i]))]
    if f["fn_screenshot"] or top in ("screenshot", "chat", "game"):
        t.append("screenshot")
    if f["sig_doc"] or top in ("document", "whiteboard"):
        t.append("document")
    if top == "meme":
        t.append("meme")
    if top == "screen_photo":
        t.append("photo_of_screen")
    if f["log_blur"] < np.log1p(60):
        t.append("blurry")
    if f["dark"] >= 0.7:
        t.append("dark")
    if f["bright"] >= 0.6:
        t.append("blown_out")
    if f["log_mp"] < np.log10(0.2):
        t.append("tiny_or_small")
    if f["nn_max"] >= 0.95:
        t.append("near_duplicate")
    if f["sig_people"] or f["sig_F"] >= 0.5 or top in ("people", "selfie"):
        t.append("people")
    if top in ("art", "product"):
        t.append("art_or_product")
    if top in ("landscape", "food"):
        t.append("scenery_or_food")
    return t or ["none_of_the_above"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    a = ap.parse_args()
    work = Path(a.work)
    d = Data(work)
    test_f, _ = pick_test_folders(d)
    lab = d.lab
    is_test = np.isin(d.folder[lab], test_f)
    dev, test = lab[~is_test], lab[is_test]
    res = {}

    # ---- 1. TEST, touched once
    yt = d.y[test]
    pb = baseline().fit(d, dev, d.y[dev]).predict(d, test)
    m2 = v2().fit(d, dev, d.y[dev])
    pv = m2.predict(d, test)
    po = d.old_score(test)
    res["test"] = {}
    for name, p in (("baseline_june_recipe", pb), ("v2", pv), ("stored_june_model_IN_SAMPLE", po)):
        r = boot_ci(yt, p, d.day[test])
        r["R@FPR5"] = round(recall_at_fpr(yt, p, 0.05), 4)
        r["R@FPR10"] = round(recall_at_fpr(yt, p, 0.10), 4)
        mb = d.src[test] == "bucket"; mk = d.src[test] == "keep"
        r["fpr_bucket_negs@t"] = round(float((p[mb] >= THRESH).mean()), 4)
        r["fpr_keep_negs@t"] = round(float((p[mk] >= THRESH).mean()), 4)
        r["prior_prec@t"] = {str(pi): round(prior_precision(r["R@t"][0], r["fpr_bucket_negs@t"], pi), 3)
                             for pi in (0.05, 0.10, 0.20)}
        res["test"][name] = r
        print(name, json.dumps(r), flush=True)
    res["test"]["paired_v2_minus_baseline"] = paired_diff(yt, pb, pv, d.day[test])
    print("paired", res["test"]["paired_v2_minus_baseline"])

    # ---- 2. all-label grouped OOF (secondary + error analysis)
    from sklearn.model_selection import GroupKFold
    ya = d.y[lab]
    oof_b = np.zeros(len(lab)); oof_v = np.zeros(len(lab))
    for tr, va in GroupKFold(5).split(lab, ya, d.folder[lab]):
        oof_b[va] = baseline().fit(d, lab[tr], ya[tr]).predict(d, lab[va])
        oof_v[va] = v2().fit(d, lab[tr], ya[tr]).predict(d, lab[va])
    res["all_grouped_cv"] = {"baseline_june_recipe": boot_ci(ya, oof_b, d.day[lab]),
                             "v2": boot_ci(ya, oof_v, d.day[lab]),
                             "paired_v2_minus_baseline": paired_diff(ya, oof_b, oof_v, d.day[lab])}
    for k in ("baseline_june_recipe", "v2"):
        o = oof_b if k.startswith("base") else oof_v
        res["all_grouped_cv"][k]["R@FPR5"] = round(recall_at_fpr(ya, o), 4)
    print("allcv", json.dumps(res["all_grouped_cv"]), flush=True)

    # thresholds at labeled-mix precision targets, from the all-label grouped OOF
    thr = {}
    for k, o in (("baseline", oof_b), ("v2", oof_v)):
        thr[k] = {str(t): thresh_for_precision(ya, o, t) for t in (0.95, 0.98, 0.99)}
    res["thresholds_from_grouped_oof"] = thr

    # ---- 3. fit on ALL labels, score the corpus
    allidx = np.arange(len(d.paths))
    full_v = v2().fit(d, lab, ya)
    full_b = baseline().fit(d, lab, ya)
    sv = full_v.predict(d, allidx); sb = full_b.predict(d, allidx); so = d.old_score(allidx)
    u = d.unl
    counts = {}
    for name, s, th in (("stored_june_model", so, {"0.7": 0.7}),
                        ("baseline_refit", sb, {"0.7": 0.7} | {f"P{k}": v for k, v in thr["baseline"].items() if v}),
                        ("v2", sv, {"0.7": 0.7} | {f"P{k}": v for k, v in thr["v2"].items() if v})):
        counts[name] = {k: {"threshold": round(t, 4), "unlabeled_predicted_junk": int((s[u] >= t).sum())}
                        for k, t in th.items()}
    res["unlabeled_counts"] = counts | {"n_unlabeled": int(len(u))}
    res["old_vs_v2_unlabeled_agreement@0.7"] = round(float(((so[u] >= .7) == (sv[u] >= .7)).mean()), 4)
    print("counts", json.dumps(res["unlabeled_counts"]), flush=True)

    # ---- errors (grouped OOF, v2 and baseline at t=0.7)
    cz = (d.C - d.C.mean(0)) / d.C.std(0)
    errors = {}
    pattern_counts = {}
    for name, o in (("v2", oof_v), ("baseline", oof_b)):
        fp = [i for j, i in enumerate(lab) if ya[j] == 0 and o[j] >= THRESH]
        fn = [i for j, i in enumerate(lab) if ya[j] == 1 and o[j] < THRESH]
        sc = dict(zip(lab, o))
        for kind, rows in (("false_positive", fp), ("false_negative", fn)):
            per = {}
            for i in rows:
                for t in tags(d, i, cz):
                    per.setdefault(t, []).append(i)
            errors[f"{name}/{kind}"] = {t: [{"item_id": item_id(str(d.paths[i])), "path": str(d.paths[i]),
                                             "score": round(float(sc[i]) * 100, 1), "source": str(d.src[i])}
                                            for i in sorted(v, key=lambda i: -sc[i])]
                                        for t, v in sorted(per.items(), key=lambda kv: -len(kv[1]))}
            pattern_counts[f"{name}/{kind}"] = {"total": len(rows)} | {t: len(v) for t, v in per.items()}
    # base rates of the same tags among all labeled positives / negatives, for context
    for cls, mask in (("labeled_junk", ya == 1), ("labeled_not_junk", ya == 0)):
        c = {}
        for i in lab[mask]:
            for t in tags(d, i, cz):
                c[t] = c.get(t, 0) + 1
        pattern_counts[cls] = {"total": int(mask.sum())} | c
    res["error_patterns"] = pattern_counts
    (work / "errors.json").write_text(json.dumps(errors, indent=1))

    # ---- 4. active-learning queue (unlabeled only, files must exist)
    rng = np.random.default_rng(SEED)
    live = np.array([i for i in u if os.path.exists(str(d.paths[i]))])
    res["queue_pool"] = {"unlabeled": int(len(u)), "unlabeled_on_disk": int(len(live))}
    rand = rng.choice(live, 150, replace=False)
    taken = set(rand.tolist())
    rest = np.array([i for i in live if i not in taken])
    # disagreement: old June model vs v2, largest |difference| where they land on
    # opposite sides of 0.7
    dis = rest[(so[rest] >= .7) != (sv[rest] >= .7)]
    dis = dis[np.argsort(-np.abs(so[dis] - sv[dis]))][:50]
    taken |= set(dis.tolist())
    rest = np.array([i for i in rest if i not in taken])
    unc = rest[np.argsort(np.abs(sv[rest] - 0.5))][:100]
    q = []
    for src, arr in (("random", rand), ("disagree", dis), ("uncertain", unc)):
        for i in arr:
            q.append({"item_id": item_id(str(d.paths[i])), "path": str(d.paths[i]), "source": src,
                      "old_score": round(float(so[i]) * 100, 1), "new_score": round(float(sv[i]) * 100, 1)})
    order = rng.permutation(len(q))
    q = [q[k] for k in order]
    (work / "junk_label_queue.json").write_text(json.dumps(q, indent=1))
    res["queue"] = {s: sum(1 for x in q if x["source"] == s) for s in ("random", "disagree", "uncertain")}
    res["queue_random_stats"] = {
        "old>=70": int((so[rand] >= .7).sum()), "v2>=70": int((sv[rand] >= .7).sum()),
        "v2>=P0.95thr": int((sv[rand] >= (thr["v2"]["0.95"] or 1)).sum())}

    # ---- save model + corpus predictions (scratch only)
    blob = pickle.dumps(full_v)
    import sklearn
    np.savez(work / "junk_model_v2.npz", model_pickle=np.frombuffer(blob, np.uint8),
             sklearn_version=sklearn.__version__, recipe=v2().name, seed=SEED,
             feature_names=np.array(d.fnames), concept_names=np.array(d.cnames),
             thresholds=json.dumps(thr["v2"]), n_train=len(lab), n_pos=int(ya.sum()))
    (work / "junk_pred_v2.json").write_text(json.dumps(
        {str(d.paths[i]): round(float(sv[i]) * 100, 1) for i in allidx}))
    dump(res, work / "final.json")
    print("queue", res["queue"], res["queue_random_stats"])


if __name__ == "__main__":
    main()
