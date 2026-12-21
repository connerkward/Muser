# Conner Ward via Opus 5.5 2026
"""Build the feature table for the junk (delete-candidate) model — read-only.

Reads COPIES of the Muser Personal sidecars from a work dir (never ~/.muser-personal)
and writes ``features.npz`` there: one row per image with the SigLIP2-b embedding plus
content-free / metadata signals. Nothing here touches a photo.

    python scripts/junk_model/features.py --work /path/to/copies

Inputs expected in --work: eval_labels.json, cleanup.json, personalness.json,
scores.json, takeout_meta.json, deleted_vectors.npz, db/ (LanceDB copy).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path

import numpy as np

SCREENSHOT_RE = re.compile(r"screen ?shot|screenshot|scrnli|capture", re.I)
CAMERA_RE = re.compile(r"^(img|dsc|dscn|dscf|p\d|pxl|g00|gopr|sam|photo|image)[_\- ]?\d", re.I)
DATE_RE = re.compile(r"^(19|20)\d{6}[_\-]\d{6}")           # 20170109_111817
HASHY_RE = re.compile(r"^[0-9a-f]{16,}|^[A-Za-z0-9_\-]{20,}\.(jpe?g|png|gif|webp)$", re.I)
RESIZED_RE = re.compile(r"\d{2,4}x\d{2,4}|_q\d\d|thumb|resize", re.I)
YEAR_RE = re.compile(r"Photos from (\d{4})")

# Named columns of the "meta" block (everything except the embedding).
META_COLS = [
    "log_blur", "dark", "bright", "log_mp", "aspect", "is_tiny", "is_small",
    "ext_png", "ext_heic", "ext_gif", "ext_jpg",
    "fn_screenshot", "fn_camera", "fn_date", "fn_hashy", "fn_resized", "fn_edited",
    "in_year_folder", "year", "roll",
    "sig_R", "sig_F", "sig_doc", "sig_people", "sig_cam",
    "aes_v2", "pickscore", "interesting", "nsfw", "has_scores",
    "nn_max", "nn_ge95", "nn_ge90", "noncanonical",
]


def load_vectors(work: Path):
    import lancedb
    t = lancedb.connect(str(work / "db")).open_table("img__siglip2_b").to_arrow()
    paths = t.column("path").to_pylist()
    X = np.asarray(t.column("vector").combine_chunks().flatten().to_numpy(zero_copy_only=False),
                   np.float32).reshape(len(paths), -1).copy()
    vec = {p: i for i, p in enumerate(paths)}
    z = np.load(work / "deleted_vectors.npz", allow_pickle=False)
    key = "ids" if "ids" in z else "paths"
    snap_ids = [str(p) for p in z[key]]
    snapX = z["X"].astype(np.float32)
    extra = [(p, snapX[i]) for i, p in enumerate(snap_ids) if p not in vec]
    if extra:
        paths = paths + [p for p, _ in extra]
        X = np.vstack([X, np.stack([x for _, x in extra])])
    X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-9
    return paths, X, len(extra)


def near_dup_stats(X: np.ndarray, chunk: int = 2048):
    n = len(X)
    nn_max = np.zeros(n, np.float32)
    ge95 = np.zeros(n, np.int32)
    ge90 = np.zeros(n, np.int32)
    for s in range(0, n, chunk):
        S = X[s:s + chunk] @ X.T
        idx = np.arange(s, min(n, s + chunk))
        S[idx - s, idx] = -1.0
        nn_max[idx] = S.max(1)
        ge95[idx] = (S >= 0.95).sum(1)
        ge90[idx] = (S >= 0.90).sum(1)
    return nn_max, ge95, ge90


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    a = ap.parse_args()
    work = Path(a.work)
    paths, X, n_snap = load_vectors(work)
    print(f"{len(paths)} embeddings ({n_snap} only in the tag-time snapshot)")
    cl = json.load(open(work / "cleanup.json"))["entries"]
    pe = json.load(open(work / "personalness.json"))["entries"]
    tm = json.load(open(work / "takeout_meta.json"))["entries"]
    sc = json.load(open(work / "scores.json"))
    scores, canon = sc["scores"], set(sc["canonical"])
    nn_max, ge95, ge90 = near_dup_stats(X)

    M = np.zeros((len(paths), len(META_COLS)), np.float32)
    folder = []
    taken = np.zeros(len(paths), np.int64)
    for i, p in enumerate(paths):
        c = cl.get(p, {})
        s = pe.get(p, {}).get("sig", {})
        t = tm.get(p, {})
        r = scores.get(p)
        base = os.path.basename(p)
        stem, ext = os.path.splitext(base)
        ext = ext.lower()
        alb = os.path.basename(os.path.dirname(p))
        folder.append(alb)
        taken[i] = int(t.get("taken") or 0)
        ym = YEAR_RE.match(alb)
        year = int(ym.group(1)) if ym else (
            time.gmtime(int(taken[i])).tm_year if taken[i] > 0 else 2015)
        w, h = c.get("w", 0), c.get("h", 0)
        mp = c.get("mp", 1.0)
        row = {
            "log_blur": np.log1p(c.get("blur", 300.0)), "dark": c.get("dark", 0.0),
            "bright": c.get("bright", 0.0), "log_mp": np.log10(max(mp, 1e-3)),
            "aspect": (max(w, h) / max(1, min(w, h))) if w and h else 1.33,
            "is_tiny": float(mp < 0.08), "is_small": float(mp < 0.2),
            "ext_png": float(ext == ".png"), "ext_heic": float(ext == ".heic"),
            "ext_gif": float(ext == ".gif"), "ext_jpg": float(ext in (".jpg", ".jpeg")),
            "fn_screenshot": float(bool(SCREENSHOT_RE.search(stem))),
            "fn_camera": float(bool(CAMERA_RE.match(stem))),
            "fn_date": float(bool(DATE_RE.match(stem))),
            "fn_hashy": float(bool(HASHY_RE.match(base))),
            "fn_resized": float(bool(RESIZED_RE.search(stem))),
            "fn_edited": float("-edited" in stem.lower()),
            "in_year_folder": float(bool(ym)), "year": float(year),
            "roll": float(bool(t.get("roll"))),
            "sig_R": s.get("R", 0.5), "sig_F": s.get("F", 0.0), "sig_doc": float(bool(s.get("doc"))),
            "sig_people": float(bool(s.get("people"))), "sig_cam": float(bool(s.get("cam"))),
            "aes_v2": (r or {}).get("aesthetic_v2", 0.5), "pickscore": (r or {}).get("pickscore", 0.5),
            "interesting": (r or {}).get("interesting", 0.5),
            "nsfw": (r or {}).get("nsfw_consensus", 0.0), "has_scores": float(r is not None),
            "nn_max": nn_max[i], "nn_ge95": np.log1p(ge95[i]), "nn_ge90": np.log1p(ge90[i]),
            "noncanonical": float(p not in canon and r is not None),
        }
        M[i] = [row[k] for k in META_COLS]

    L = json.load(open(work / "eval_labels.json"))
    flag = np.array([L.get(p, {}).get("flag") or "" for p in paths])
    label = np.array([L.get(p, {}).get("label") or "" for p in paths])
    np.savez(work / "features.npz", paths=np.array(paths), X=X.astype(np.float16), M=M,
             cols=np.array(META_COLS), folder=np.array(folder), taken=taken,
             flag=flag, label=label)
    print(f"wrote features.npz: {len(paths)} rows, {len(META_COLS)} meta cols; "
          f"labeled delete={int((flag == 'delete').sum())} keep={int((flag == 'keep').sum())} "
          f"bucket-only={int(((label != '') & (flag == '')).sum())}; "
          f"labels without an embedding={sum(1 for p in L if p not in set(paths))}")


if __name__ == "__main__":
    main()
