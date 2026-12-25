"""Image metadata record (CEN-79): schema_version 1, ids, validator. Pure stdlib."""
from __future__ import annotations

import hashlib
from pathlib import Path

SCHEMA_VERSION = 1
PROVENANCE = ("conner", "harvested", "derived", "agent")
_LISTS = ("path_history", "why", "note_ids", "wiki_refs", "links", "related_image_ids", "board_ids", "tags", "palette")
_PERCEPTION = ("caption", "ocr", "tags", "aesthetic", "junk", "nsfw", "ai_likelihood", "palette",
               "embedding_model", "embedding_version")


def content_hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def image_id(data_or_hash) -> str:
    h = data_or_hash if isinstance(data_or_hash, str) else content_hash(data_or_hash)
    return "img_" + h[:32]


def file_image_id(path) -> str:
    return image_id(Path(path).read_bytes())


def new_record(data: bytes, why: str | None = None, at: str | None = None, **fields) -> dict:
    h = content_hash(data)
    rec = {"schema_version": SCHEMA_VERSION, "image_id": image_id(h), "content_hash": h,
           "why": [], "path_history": [], "excluded": False}
    if why:
        rec["why"].append({"text": why, "at": at, "provenance": "conner"})
    rec.update(fields)
    return rec


def append_why(rec: dict, text: str, at: str, provenance: str = "conner") -> dict:
    """Append-only: earlier why entries are never modified."""
    rec["why"] = [*rec.get("why", []), {"text": text, "at": at, "provenance": provenance}]
    return rec


def validate(rec: dict) -> list[str]:
    """Return a list of error strings (empty = valid)."""
    e = []
    if not isinstance(rec, dict):
        return ["record must be an object"]
    if rec.get("schema_version") != SCHEMA_VERSION:
        e.append("schema_version must be %d" % SCHEMA_VERSION)
    h = rec.get("content_hash")
    if not (isinstance(h, str) and len(h) == 64 and all(c in "0123456789abcdef" for c in h)):
        e.append("content_hash must be 64 hex chars")
    elif rec.get("image_id") != image_id(h):
        e.append("image_id does not match content_hash")
    for k in _LISTS:
        if k in rec and not isinstance(rec[k], list):
            e.append(f"{k} must be a list")
    for i, w in enumerate(rec.get("why") or []):
        if not isinstance(w, dict) or not w.get("text"):
            e.append(f"why[{i}] needs text")
        elif w.get("provenance") not in PROVENANCE:
            e.append(f"why[{i}].provenance must be one of {PROVENANCE}")
    prov = rec.get("provenance") or {}
    for k, v in prov.items():
        if v not in PROVENANCE:
            e.append(f"provenance[{k}] must be one of {PROVENANCE}")
    for k in _PERCEPTION:
        if k in rec and prov.get(k) != "derived":
            e.append(f"{k} must carry provenance 'derived'")
    if rec.get("excluded") is True and rec.get("drive_file_id"):
        pass  # excluded records may exist locally; export filters them (see exportable)
    return e


def exportable(rec: dict) -> bool:
    """Excluded (proj-securestore) records are never exported to the hosted replica."""
    return not rec.get("excluded") and not any(
        "proj-securestore" in (p.get("path") or "") for p in rec.get("path_history") or [])
