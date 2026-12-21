# Conner Ward via Opus 5.5 2026
"""Shared data loading, model recipes and metrics for the junk-model experiments.

All inputs are COPIES in a work dir (see features.py). Deterministic: SEED everywhere.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

SEED = 20261221
THRESH = 0.70          # the operating point the June model reported at


# ---------------------------------------------------------------- data
class Data:
    def __init__(self, work: Path):
        z = np.load(work / "features.npz", allow_pickle=False)
        self.paths = z["paths"]
        self.E = z["X"].astype(np.float32)
        self.M = z["M"].astype(np.float32)
        self.cols = list(z["cols"])
        self.folder = z["folder"]
        self.taken = z["taken"]
        self.flag = z["flag"]
        self.label = z["label"]
        c = np.load(work / "concepts.npz")
        self.cnames = list(c["names"])
        self.C = self.E @ c["T"].T                     # zero-shot concept cosines
        self.F = np.hstack([self.M, self.C])           # tabular block (meta + concepts)
        self.fnames = self.cols + ["c_" + n for n in self.cnames]
        pos = self.flag == "delete"
        keep = self.flag == "keep"
        bucket = (self.label != "") & (self.flag == "")
        self.src = np.where(pos, "delete", np.where(keep, "keep", np.where(bucket, "bucket", "")))
        self.lab = np.where(self.src != "")[0]          # labeled row indices
        self.unl = np.where(self.src == "")[0]
        self.y = pos.astype(int)
        # bootstrap clusters: folder + capture day (bursts / same event stay together)
        day = np.where(self.taken > 0, self.taken // 86400, -np.arange(len(self.taken)) - 1)
        self.day = np.array([f"{f}|{d}" for f, d in zip(self.folder, day)])
        old = np.load(work / "delete_model.npz", allow_pickle=True)
        self.old_w = old["coef"].astype(np.float32)
        self.old_b = float(old["intercept"])

    def old_score(self, idx):
        return 1 / (1 + np.exp(-(self.E[idx] @ self.old_w + self.old_b)))


def pick_test_folders(d: Data, seed: int = SEED, lo=0.18, hi=0.32, min_neg=150):
    """PRE-REGISTERED held-out split, chosen before any model is scored: shuffle folders
    with a seed, add folders until the TEST share of labels is in [lo, hi] with at least
    ``min_neg`` negatives; try successive seeds until that holds. No metric is consulted."""
    folders = sorted(set(d.folder[d.lab]))
    n_lab = len(d.lab)
    for s in range(seed, seed + 1000):
        rng = np.random.default_rng(s)
        order = list(rng.permutation(folders))
        test = []
        for f in order:
            test.append(f)
            m = np.isin(d.folder[d.lab], test)
            share = m.mean()
            if share >= lo:
                break
        neg = int((m & (d.y[d.lab] == 0)).sum())
        if lo <= share <= hi and neg >= min_neg:
            return sorted(test), s
    raise RuntimeError("no split satisfied the rule")


# ---------------------------------------------------------------- recipes
def _lr(C=1.0):
    from sklearn.linear_model import LogisticRegression
    return LogisticRegression(max_iter=4000, C=C, class_weight="balanced")


def _hgb(**kw):
    from sklearn.ensemble import HistGradientBoostingClassifier
    p = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=30,
             l2_regularization=1.0, class_weight="balanced", random_state=SEED)
    p.update(kw)
    return HistGradientBoostingClassifier(**p)


class Recipe:
    """fit(d, idx, y) then predict(d, idx) -> P(junk). ``idx`` are row indices into Data."""
    name = "base"

    def fit(self, d, idx, y):
        raise NotImplementedError

    def predict(self, d, idx):
        raise NotImplementedError


class LREmb(Recipe):
    def __init__(self, C=1.0, pu_n=0, pu_w=0.0):
        self.C, self.pu_n, self.pu_w = C, pu_n, pu_w
        self.name = f"logreg_emb_C{C}" + (f"_pu{pu_n}w{pu_w}" if pu_n else "")

    def fit(self, d, idx, y):
        X, yy, w = d.E[idx], y, np.ones(len(idx))
        if self.pu_n:
            # PU-style: a random draw of UNLABELED images enters as down-weighted negatives
            rng = np.random.default_rng(SEED)
            u = rng.choice(d.unl, size=min(self.pu_n, len(d.unl)), replace=False)
            X = np.vstack([X, d.E[u]]); yy = np.concatenate([y, np.zeros(len(u), int)])
            w = np.concatenate([w, np.full(len(u), self.pu_w)])
        self.m = _lr(self.C)
        # class balance computed on the labeled part only, then PU weights applied on top
        self.m.set_params(class_weight=None)
        npos, nneg = yy[w == 1].sum(), (yy[w == 1] == 0).sum()
        cw = np.where(yy == 1, len(y) / (2 * npos), len(y) / (2 * nneg))
        self.m.fit(X, yy, sample_weight=cw * w)
        return self

    def predict(self, d, idx):
        return self.m.predict_proba(d.E[idx])[:, 1]


class LREmbMeta(Recipe):
    def __init__(self, C=1.0, scale=1.0):
        self.C, self.scale = C, scale
        self.name = f"logreg_emb+meta_C{C}"

    def _X(self, d, idx):
        return np.hstack([d.E[idx], self.scale * (d.F[idx] - self.mu) / self.sd])

    def fit(self, d, idx, y):
        self.mu = d.F[idx].mean(0); self.sd = d.F[idx].std(0) + 1e-6
        self.m = _lr(self.C).fit(self._X(d, idx), y)
        return self

    def predict(self, d, idx):
        return self.m.predict_proba(self._X(d, idx))[:, 1]


class HGBMeta(Recipe):
    name = "hgb_meta_only"

    def fit(self, d, idx, y):
        self.m = _hgb().fit(d.F[idx], y); return self

    def predict(self, d, idx):
        return self.m.predict_proba(d.F[idx])[:, 1]


class HGBPCA(Recipe):
    def __init__(self, k=64):
        self.k = k; self.name = f"hgb_pca{k}+meta"

    def fit(self, d, idx, y):
        from sklearn.decomposition import PCA
        self.p = PCA(self.k, random_state=SEED).fit(d.E[idx])
        self.m = _hgb().fit(np.hstack([self.p.transform(d.E[idx]), d.F[idx]]), y); return self

    def predict(self, d, idx):
        return self.m.predict_proba(np.hstack([self.p.transform(d.E[idx]), d.F[idx]]))[:, 1]


class Stack(Recipe):
    """Logreg-on-embedding score (out-of-fold inside the training set, so the tree never
    sees an in-sample score) + meta + concept cosines -> gradient-boosted trees."""

    def __init__(self, C=1.0, inner=5, **hgb_kw):
        self.C, self.inner, self.kw = C, inner, hgb_kw
        self.name = f"stack_lrC{C}+hgb" + ("".join(f"_{k}{v}" for k, v in hgb_kw.items()))

    def fit(self, d, idx, y):
        from sklearn.model_selection import GroupKFold, StratifiedKFold
        oof = np.zeros(len(idx))
        g = d.folder[idx]
        if len(set(g)) >= self.inner:
            splits = GroupKFold(self.inner).split(idx, y, g)
        else:
            splits = StratifiedKFold(self.inner, shuffle=True, random_state=SEED).split(idx, y)
        for tr, va in splits:
            oof[va] = _lr(self.C).fit(d.E[idx[tr]], y[tr]).predict_proba(d.E[idx[va]])[:, 1]
        self.lr = _lr(self.C).fit(d.E[idx], y)
        self.m = _hgb(**self.kw).fit(np.column_stack([oof, d.F[idx]]), y)
        return self

    def predict(self, d, idx):
        s = self.lr.predict_proba(d.E[idx])[:, 1]
        return self.m.predict_proba(np.column_stack([s, d.F[idx]]))[:, 1]


# ---------------------------------------------------------------- metrics
def point_metrics(y, p, t=THRESH):
    from sklearn.metrics import average_precision_score, roc_auc_score
    pred = p >= t
    tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum())
    return {"AP": float(average_precision_score(y, p)) if 0 < y.sum() < len(y) else float("nan"),
            "AUC": float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else float("nan"),
            "P@t": tp / max(1, tp + fp), "R@t": tp / max(1, int(y.sum())),
            "FPR@t": fp / max(1, int((y == 0).sum())), "n": int(len(y)), "pos": int(y.sum())}


def boot_ci(y, p, clusters, t=THRESH, B=1000, seed=SEED):
    """Cluster bootstrap (resample folder|capture-day clusters) -> 95% CIs."""
    rng = np.random.default_rng(seed)
    uc, inv = np.unique(clusters, return_inverse=True)
    members = [np.where(inv == k)[0] for k in range(len(uc))]
    keys = ["AP", "AUC", "P@t", "R@t", "FPR@t"]
    out = {k: [] for k in keys}
    for _ in range(B):
        pick = rng.integers(0, len(uc), len(uc))
        ii = np.concatenate([members[k] for k in pick])
        if y[ii].sum() in (0, len(ii)):
            continue
        m = point_metrics(y[ii], p[ii], t)
        for k in keys:
            out[k].append(m[k])
    pm = point_metrics(y, p, t)
    return {k: [round(pm[k], 4), round(float(np.percentile(out[k], 2.5)), 4),
                round(float(np.percentile(out[k], 97.5)), 4)] for k in keys} | \
        {"n": pm["n"], "pos": pm["pos"]}


def prior_precision(tpr, fpr, prior):
    """Precision the model would have on a population whose junk share is ``prior``."""
    return tpr * prior / max(1e-9, tpr * prior + fpr * (1 - prior))


def thresh_for_precision(y, p, target):
    """Lowest threshold whose precision on (y, p) is >= target (None if never)."""
    order = np.argsort(-p)
    ys = y[order]; tp = np.cumsum(ys); k = np.arange(1, len(ys) + 1)
    prec = tp / k
    ok = np.where(prec >= target)[0]
    if not len(ok):
        return None
    return float(p[order][ok.max()])


def dump(obj, path):
    Path(path).write_text(json.dumps(obj, indent=1, default=float))


# ---------------------------------------------------------------- more recipes (round 2)
GROUPS = {
    "pixel": ["log_blur", "dark", "bright", "log_mp", "aspect", "is_tiny", "is_small"],
    "file": ["ext_png", "ext_heic", "ext_gif", "ext_jpg", "fn_screenshot", "fn_camera", "fn_date",
             "fn_hashy", "fn_resized", "fn_edited"],
    "album_year": ["in_year_folder", "year", "roll"],
    "personal_sig": ["sig_R", "sig_F", "sig_doc", "sig_people", "sig_cam"],
    "aesthetic": ["aes_v2", "pickscore", "interesting", "nsfw", "has_scores"],
    "neardup": ["nn_max", "nn_ge95", "nn_ge90", "noncanonical"],
}


class LREmbCols(LREmbMeta):
    """Embedding + a named subset of tabular columns (ablation), optional spline expansion."""

    def __init__(self, groups, C=1.0, spline=False, concepts=False):
        super().__init__(C)
        self.groups, self.spline, self.concepts = groups, spline, concepts
        self.name = "logreg_emb+" + "+".join(groups) + ("+concepts" if concepts else "") + \
            ("_spline" if spline else "") + f"_C{C}"

    def _cols(self, d):
        want = [c for g in self.groups for c in GROUPS[g]]
        if self.concepts:
            want += ["c_" + n for n in d.cnames]
        return [d.fnames.index(c) for c in want]

    def _X(self, d, idx):
        T = d.F[idx][:, self.ci]
        if self.spline:
            T = self.st.transform(T)
        return np.hstack([d.E[idx], self.scale * (T - self.mu) / self.sd])

    def fit(self, d, idx, y):
        self.ci = self._cols(d)
        T = d.F[idx][:, self.ci]
        if self.spline:
            from sklearn.preprocessing import SplineTransformer
            self.st = SplineTransformer(n_knots=5, degree=3, knots="quantile").fit(T)
            T = self.st.transform(T)
        self.mu = T.mean(0); self.sd = T.std(0) + 1e-6
        self.m = _lr(self.C).fit(self._X(d, idx), y)
        return self


class KNN(Recipe):
    def __init__(self, k=25):
        self.k = k; self.name = f"knn{k}_cos"

    def fit(self, d, idx, y):
        self.Etr, self.ytr = d.E[idx], y
        self.wpos = len(y) / (2 * y.sum()); self.wneg = len(y) / (2 * (len(y) - y.sum()))
        return self

    def predict(self, d, idx):
        S = d.E[idx] @ self.Etr.T
        nn = np.argpartition(-S, self.k, axis=1)[:, :self.k]
        yy = self.ytr[nn]
        pos = (yy * self.wpos).sum(1); neg = ((1 - yy) * self.wneg).sum(1)
        return pos / (pos + neg)


class Avg(Recipe):
    def __init__(self, *parts):
        self.parts = parts; self.name = "avg(" + ",".join(p.name for p in parts) + ")"

    def fit(self, d, idx, y):
        for p in self.parts:
            p.fit(d, idx, y)
        return self

    def predict(self, d, idx):
        return np.mean([p.predict(d, idx) for p in self.parts], axis=0)


def recall_at_fpr(y, p, fpr=0.05):
    neg = np.sort(p[y == 0])[::-1]
    k = int(np.floor(fpr * len(neg)))
    t = neg[k] if k < len(neg) else -1
    return float((p[y == 1] > t).mean())
