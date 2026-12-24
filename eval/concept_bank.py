"""CEN-72: how much does search lose when a query vector is built from a pre-embedded concept bank?

Corpus and queries are COCO 2014 5k test. The bank is mined from captions of images that supply no
queries. Every method is scored against the true text encoder on the same corpus.

    python -m eval.concept_bank embed            # vectors + bank -> eval-cache (slow)
    python -m eval.concept_bank score [--picks picks.json]
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

CACHE = Path.home() / ".muser" / "bench-cache" / "concept-bank"
N_CORPUS, N_QUERIES, BANK_SIZE, MIN_COUNT = 2000, 1000, 3000, 3
STOP = set("a an the of on in at to and with is are it its his her their there this that for by from "
           "as be being has have some one two while near next up down out into over".split())


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def ngrams(w: list[str], top: int = 3):
    for n in range(top, 0, -1):
        for i in range(len(w) - n + 1):
            g = w[i:i + n]
            if g[0] not in STOP and g[-1] not in STOP:
                yield i, n, " ".join(g)


def load(seed: int = 0):
    """(image paths, one query caption per query image, bank phrases)."""
    import random

    from datasets import load_dataset

    ds = load_dataset("nlphuji/mscoco_2014_5k_test_image_text_retrieval",
                      revision="refs/convert/parquet", split="test")
    idx = list(range(len(ds)))
    random.Random(seed).shuffle(idx)
    corpus, held_out = idx[:N_CORPUS], idx[N_CORPUS:]
    (CACHE / "img").mkdir(parents=True, exist_ok=True)
    paths, queries = [], []
    for k, i in enumerate(corpus):
        row = ds[i]
        path = CACHE / "img" / f"{i}.jpg"
        if not path.exists():
            row["image"].convert("RGB").save(path, "JPEG", quality=90)
        paths.append(str(path))
        if k < N_QUERIES:
            queries.append(row["caption"][0].strip())
    counts: Counter = Counter()
    for caps in ds.select(held_out)["caption"]:
        for c in caps:
            counts.update({g for _, _, g in ngrams(words(c))})
    common = [(g, n) for g, n in counts.items() if n >= MIN_COUNT]
    # half the bank for single words, half for phrases, so frequent words do not crowd phrases out
    single = sorted((x for x in common if " " not in x[0]), key=lambda x: (-x[1], x[0]))[:BANK_SIZE // 2]
    multi = sorted((x for x in common if " " in x[0]), key=lambda x: (-x[1], x[0]))[:BANK_SIZE - len(single)]
    return paths, queries, [g for g, _ in single + multi]


def embed(model_name: str) -> None:
    from muser.registry import load_model

    paths, queries, bank = load()
    model = load_model(model_name)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(CACHE / "queries.npy", model.embed_queries(queries))
    np.save(CACHE / "bank.npy", model.embed_queries(bank))
    (CACHE / "text.json").write_text(json.dumps({"model": model_name, "queries": queries, "bank": bank}))
    chunks = []
    for i in range(0, len(paths), 16):
        chunks.append(model.embed_images(paths[i:i + 16]))
        if i % 160 == 0:
            print(f"images {i}/{len(paths)}", flush=True)
    np.save(CACHE / "images.npy", np.concatenate(chunks))


def unit(v: np.ndarray) -> np.ndarray:
    return v / (np.linalg.norm(v) + 1e-12)


def lexical(query: str, bank_index: dict[str, int]) -> list[int]:
    """Longest non-overlapping bank phrases that literally occur in the query."""
    used, out = set(), []
    for i, n, g in ngrams(words(query)):
        span = set(range(i, i + n))
        if g in bank_index and not span & used:
            used |= span
            out.append(bank_index[g])
    return out


def results_for(vectors, images, truth):
    """recall@1/5/10 and the top-9 set per query. A None vector (no concept found) is a miss."""
    hits, tops = {1: 0, 5: 0, 10: 0}, []
    for v, t in zip(vectors, truth):
        order = [] if v is None else np.argsort(-(images @ v), kind="stable")[:10].tolist()
        for k in hits:
            hits[k] += t in order[:k]
        tops.append(set(order[:9]))
    return {k: h / len(truth) for k, h in hits.items()}, tops


def methods(q: np.ndarray, b: np.ndarray, queries: list[str], bank: list[str]):
    from scipy.optimize import nnls

    index = {g: i for i, g in enumerate(bank)}
    sims = q @ b.T
    out = {"true text encoder": list(q)}
    out["literal words in query"] = [
        unit(b[ix].sum(0)) if (ix := lexical(t, index)) else None for t in queries]
    for k in (1, 3, 5, 10):
        top = np.argsort(-sims, axis=1)[:, :k]
        out[f"oracle nearest-{k}"] = [unit((sims[i, ix, None] * b[ix]).sum(0)) for i, ix in enumerate(top)]
    fitted = []
    for i, ix in enumerate(np.argsort(-sims, axis=1)[:, :200]):
        w, _ = nnls(b[ix].T.astype(float), q[i].astype(float))
        fitted.append(unit(w @ b[ix]))
    out["closest mix to the true vector"] = fitted
    return out


def score(picks_file: str | None) -> None:
    text = json.loads((CACHE / "text.json").read_text())
    q, b, images = (np.load(CACHE / f"{n}.npy") for n in ("queries", "bank", "images"))
    truth = list(range(len(text["queries"])))  # query i belongs to image i
    all_methods = methods(q, b, text["queries"], text["bank"])
    _, reference = results_for(all_methods["true text encoder"], images, truth)

    def table(rows, subset):
        print(f"\n{len(subset)} queries, {len(images)} images, bank {len(text['bank'])}, {text['model']}")
        print("| query vector | recall@1 | recall@5 | recall@10 | top-9 shared with true encoder |")
        print("|---|---|---|---|---|")
        for name, vecs in rows.items():
            r, tops = results_for([vecs[i] for i in subset], images, [truth[i] for i in subset])
            shared = np.mean([len(t & reference[i]) / 9 for t, i in zip(tops, subset)])
            print(f"| {name} | {r[1]:.3f} | {r[5]:.3f} | {r[10]:.3f} | {shared:.2f} |")

    table(all_methods, truth)
    if picks_file:
        picks = json.loads(Path(picks_file).read_text())  # {query index: {phrase: weight}}
        index = {g: i for i, g in enumerate(text["bank"])}
        agent, asked, found = {}, 0, 0
        for key, chosen in picks.items():
            have = {index[p]: w for p, w in chosen.items() if p in index}
            asked, found = asked + len(chosen), found + len(have)
            agent[int(key)] = unit(sum(w * b[i] for i, w in have.items())) if have else None
        subset = sorted(agent)
        rows = {n: all_methods[n] for n in ("true text encoder", "literal words in query",
                                             "oracle nearest-5", "closest mix to the true vector")}
        rows["agent-picked concepts"] = agent
        table(rows, subset)
        print(f"\nagent phrases found in bank: {found}/{asked}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["embed", "score"])
    ap.add_argument("--model", default="siglip2-b")
    ap.add_argument("--picks")
    a = ap.parse_args()
    embed(a.model) if a.step == "embed" else score(a.picks)
