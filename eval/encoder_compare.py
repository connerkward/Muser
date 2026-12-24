"""CEN-72 alternative (a): another text+image encoder on the same corpus and queries as concept_bank.py.

    python -m eval.encoder_compare google/embeddinggemma-2

Run `python -m eval.concept_bank embed` first; this reuses its queries and images.
EmbeddingGemma 2 needs transformers>=5, newer than Muser's pin, so run it in a separate environment.
"""
from __future__ import annotations

import random
import sys

import numpy as np
from PIL import Image

from eval.concept_bank import CACHE, N_CORPUS, results_for


def main(model_id: str) -> None:
    import json

    from sentence_transformers import SentenceTransformer

    queries = json.loads((CACHE / "text.json").read_text())["queries"]
    order = list(range(5000))  # the same seeded order concept_bank.load() uses
    random.Random(0).shuffle(order)
    paths = [CACHE / "img" / f"{i}.jpg" for i in order[:N_CORPUS]]

    # the model card: never float16; float32 on CPUs. Audio tower is not needed.
    model = SentenceTransformer(model_id, device="cpu", config_kwargs={"audio_config": None},
                                model_kwargs={"torch_dtype": "float32"})
    q = model.encode(queries, prompt_name="SearchQuery", normalize_embeddings=True, batch_size=64)
    # checkpoint each batch: on CPU the corpus takes hours, and a rerun resumes here
    parts = CACHE / f"parts-{model_id.replace('/', '--')}"
    parts.mkdir(exist_ok=True)
    chunks = []
    for i in range(0, len(paths), 16):
        part = parts / f"{i:05d}.npy"
        if not part.exists():
            batch = [{"image": Image.open(p).convert("RGB")} for p in paths[i:i + 16]]
            tmp = parts / "tmp.npy"
            np.save(tmp, model.encode(batch, normalize_embeddings=True, batch_size=16))
            tmp.replace(part)
        chunks.append(np.load(part))
        if i % 160 == 0:
            print(f"images {i}/{len(paths)}", flush=True)
    images = np.concatenate(chunks)
    np.save(CACHE / "images-alt.npy", images)
    np.save(CACHE / "queries-alt.npy", q)

    truth = list(range(len(queries)))
    print(f"\n{len(queries)} queries, {len(images)} images, {model_id}")
    print("| dims | recall@1 | recall@5 | recall@10 |\n|---|---|---|---|")
    for dims in (768, 512, 256):
        cut = [v[:, :dims] / np.linalg.norm(v[:, :dims], axis=1, keepdims=True) for v in (q, images)]
        r, _ = results_for(list(cut[0]), cut[1], truth)
        print(f"| {dims} | {r[1]:.3f} | {r[5]:.3f} | {r[10]:.3f} |")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "google/embeddinggemma-2")
