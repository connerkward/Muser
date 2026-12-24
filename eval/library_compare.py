"""CEN-72: blind side-by-side of two encoders on your own images and queries.

    python -m eval.library_compare run siglip2-b FOLDER queries.txt
    python -m eval.library_compare run google/embeddinggemma-2 FOLDER queries.txt   # needs transformers>=5
    python -m eval.library_compare report

A model id with "/" loads through sentence-transformers; other names come from muser.registry.
Both runs see the same seeded sample of the folder. queries.txt holds one query per line.
Everything stays on this machine, under ~/.muser/bench-cache/library-compare.
"""
from __future__ import annotations

import argparse
import html
import json
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

OUT = Path.home() / ".muser" / "bench-cache" / "library-compare"
EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def run(model_id: str, folder: str, queries_file: str, limit: int, k: int) -> None:
    paths = sorted(str(p) for p in Path(folder).expanduser().resolve().rglob("*")
                   if p.suffix.lower() in EXTS and not p.name.startswith(".")
                   and "proj-securestore" not in str(p))
    random.Random(0).shuffle(paths)
    paths = paths[:limit]
    queries = [q.strip() for q in Path(queries_file).read_text().splitlines() if q.strip()]
    if not paths or not queries:
        sys.exit("no images or no queries")

    if "/" in model_id:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(model_id, config_kwargs={"audio_config": None},
                                    model_kwargs={"torch_dtype": "float32"})
        q = model.encode(queries, prompt_name="SearchQuery", normalize_embeddings=True)

        def embed(batch):
            images = []
            for p in batch:
                im = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
                im.thumbnail((1024, 1024))
                images.append({"image": im})
            return model.encode(images, normalize_embeddings=True, batch_size=len(images))
    else:
        from muser.registry import load_model

        model = load_model(model_id)
        q = model.embed_queries([s.lower() for s in queries])  # muser lowercases queries
        embed = model.embed_images

    vecs, kept = [], []
    for i in range(0, len(paths), 16):
        batch = paths[i:i + 16]
        try:
            vecs.append(embed(batch))
            kept += batch
        except OSError as e:  # unreadable file
            print(f"skipped a batch at {i}: {e}", file=sys.stderr)
        print(f"images {min(i + 16, len(paths))}/{len(paths)}", flush=True)
    scores = np.asarray(q) @ np.concatenate(vecs).T

    OUT.mkdir(parents=True, exist_ok=True)
    result = {"model": model_id, "images": len(kept), "queries": queries,
              "top": [[kept[j] for j in np.argsort(-row)[:k]] for row in scores]}
    (OUT / f"{model_id.replace('/', '--')}.json").write_text(json.dumps(result))


def report() -> None:
    runs = [json.loads(p.read_text()) for p in sorted(OUT.glob("*.json"))]
    if len(runs) != 2 or runs[0]["queries"] != runs[1]["queries"] or runs[0]["images"] != runs[1]["images"]:
        sys.exit(f"need exactly two runs in {OUT}, on the same queries and images")
    rows = []
    for n, query in enumerate(runs[0]["queries"]):
        order = random.Random(n).sample([0, 1], 2)  # left/right swaps per query, so judging is blind
        cols = "".join(
            f'<div><b>{side}</b><br>' + "".join(
                f'<img src="{html.escape(Path(p).as_uri())}">' for p in runs[m]["top"][n]) + "</div>"
            for side, m in zip("AB", order))
        key = ", ".join(f"{side} = {runs[m]['model']}" for side, m in zip("AB", order))
        rows.append(f"<h3>{n + 1}. {html.escape(query)}</h3><section>{cols}</section>"
                    f"<details><summary>which model</summary>{html.escape(key)}</details>")
    page = ("<!doctype html><meta charset=utf-8><style>section{display:flex;gap:24px}"
            "section div{flex:1}img{width:18%;aspect-ratio:1;object-fit:cover;margin:1%}</style>"
            + "".join(rows))
    (OUT / "report.html").write_text(page)
    print(OUT / "report.html")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("model")
    r.add_argument("folder")
    r.add_argument("queries")
    r.add_argument("--limit", type=int, default=2000)
    r.add_argument("-k", type=int, default=10)
    sub.add_parser("report")
    a = ap.parse_args()
    report() if a.cmd == "report" else run(a.model, a.folder, a.queries, a.limit, a.k)
