# Conner Ward via Opus 5.5 2026
"""Embed a fixed set of zero-shot concept prompts with the local SigLIP2-b text tower.

Writes concepts.npz (names, T) into --work. Used only to DESCRIBE error patterns and as
optional tree-model features (cosine to each concept). Local, offline (HF cache).

    HF_HUB_OFFLINE=1 python scripts/junk_model/concepts.py --work /path/to/copies
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

CONCEPTS = {
    "screenshot": "a screenshot of a phone or computer screen",
    "meme": "an internet meme with text caption",
    "document": "a photo of a document, receipt or page of text",
    "blurry": "a blurry out of focus photo",
    "dark": "a very dark underexposed photo",
    "accidental": "an accidental photo of the floor or pocket",
    "screen_photo": "a photo of a computer monitor or tv screen",
    "whiteboard": "a whiteboard or notes",
    "product": "a product photo from an online store",
    "people": "a photo of friends or family",
    "selfie": "a selfie",
    "landscape": "a landscape photo",
    "food": "a photo of food",
    "chat": "a screenshot of a text message conversation",
    "game": "a video game screenshot",
    "art": "a painting or artwork",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    a = ap.parse_args()
    from muser.registry import load_model
    T = np.asarray(load_model("siglip2-b").embed_queries(list(CONCEPTS.values())), np.float32)
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    np.savez(Path(a.work) / "concepts.npz", names=np.array(list(CONCEPTS)), T=T)
    print(T.shape)


if __name__ == "__main__":
    main()
