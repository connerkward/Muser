"""Build CEN-79 image records from the local index and facet sidecars (the CEN-78 producer). Local only.

A rebuild refreshes what is derived from the machine (path history, dimensions, perception) and keeps
everything else from the previous records file, so capture-why and other intent fields are never lost.
"""
from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from muser.card import all_whys, use_history
from muser.feedback import Feedback
from muser.imagerecord import file_image_id, content_hash, image_id
from muser.ingest import Whys
from muser.links import Names, links, refresh
from muser.paths import MUSER_HOME
from muser.replica import load_records
from muser.source import drive_id, source

_DERIVED = ("caption", "ocr", "aesthetic", "junk", "nsfw", "ai_likelihood", "palette", "embedding_model")


def _json(path: Path) -> dict:
    """A sidecar, or {} if it was never written. A corrupt one raises: never export from half the data."""
    return json.loads(path.read_text()) if path.exists() else {}


def _captions(path: Path) -> dict:
    out = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                if row.get("caption"):
                    out[row.get("path")] = row["caption"]
    return out


def _fresh(entry: dict | None, st: os.stat_result) -> dict:
    """A facet entry, only if the file has not changed since it was computed."""
    if entry and entry.get("m") == st.st_mtime_ns and entry.get("s") == st.st_size:
        return entry
    return {}


def _junk(entry: dict) -> int | None:
    if not entry:
        return None
    from muser.personal.cleanup import delete_score
    return delete_score(entry)[0]


def _stamp(ts: float) -> str:
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _look(path: str) -> tuple[tuple[int, int] | None, str | None]:
    """(dimensions, when the camera says it was taken, in the camera's own local time)."""
    try:
        from PIL import Image
        with Image.open(path) as im:
            taken = im.getexif().get_ifd(0x8769).get(0x9003)       # DateTimeOriginal
            try:
                taken = datetime.strptime(str(taken), "%Y:%m:%d %H:%M:%S").strftime("%Y-%m-%dT%H:%M:%S")
            except ValueError:
                taken = None
            return im.size, taken
    except Exception:
        return None, None


class Known:
    """What was read from each file, kept in image_ids.json while its mtime and size stay the same: 45,000 files are not read again to
    make the records, and an image is found by its id at once. Only a cache; deleting it costs time, nothing else."""

    def __init__(self, root: Path = MUSER_HOME):
        self.file = Path(root) / "image_ids.json"
        try:
            self.entries = json.loads(self.file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self.entries = {}

    def look(self, path: str) -> tuple[os.stat_result, str, tuple[int, int] | None, str | None]:
        """(stat, content hash, dimensions, camera date). Raises OSError if the file cannot be read."""
        st = os.stat(path)
        e = self.entries.get(path)
        if not e or e[:2] != [st.st_mtime_ns, st.st_size]:
            h = content_hash(Path(path).read_bytes())
            dims, taken = _look(path)
            e = self.entries[path] = [st.st_mtime_ns, st.st_size, h, dims and list(dims), taken]
        return st, e[2], e[3] and tuple(e[3]), e[4]

    def paths_of(self, iid: str) -> list[str]:
        return [p for p, e in self.entries.items() if image_id(e[2]) == iid]

    def save(self) -> None:
        self.file.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.file.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.entries, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.file)


def _merge_whys(old: list[dict], new: list[dict]) -> list[dict]:
    """Earlier entries stay exactly as they are; only what was not said before is added."""
    said = {(w["text"], w.get("provenance")) for w in old}
    return [*old, *(w for w in new if (w["text"], w["provenance"]) not in said)]


def build_records(paths, model: str, previous: list[dict] | None = None, root: Path = MUSER_HOME,
                  known: Known | None = None):
    """Return (records sorted by image_id, stats). Byte-identical files share one record."""
    root = Path(root)
    captions = _captions(root / "captions.jsonl")
    scores_file = _json(root / "scores.json")
    scores, dupes = scores_file.get("scores", {}), scores_file.get("dupes", {})
    color = _json(root / "color.json").get("entries", {})
    aidet = _json(root / "aidet.json").get("entries", {})
    ocr = _json(root / "ocr.json").get("entries", {})
    methods = _json(root / "clusters.json").get("methods", {})
    cluster_of = {p: f"hdbscan:{cid}" for cid, members in methods.get("hdbscan", {}).get("members", {}).items()
                  if cid != "-1" for p in members}

    cleanup = _json(root / "cleanup.json").get("entries", {})
    feedback = Feedback(root)
    boards = feedback.list_boards()
    whys, use = all_whys(Whys(root).all(), boards), use_history(feedback.events())

    records = {r["image_id"]: dict(r) for r in previous or []}
    by_path, seen, looked, missing = {}, {}, {}, 0
    known = known or Known(root)
    for p in sorted(paths):
        try:
            st, h, dims, taken = known.look(p)
        except OSError:
            missing += 1
            continue
        looked[p] = dims, taken
        iid = image_id(h)
        by_path[p] = iid
        seen.setdefault(iid, []).append((p, st, h))

    for iid, files in seen.items():
        rec = records.get(iid) or {"schema_version": 1, "image_id": iid, "content_hash": files[0][2],
                                   "why": [], "path_history": [], "excluded": False}
        for key in _DERIVED:
            rec.pop(key, None)
        known = {h.get("path") for h in rec.get("path_history", [])}
        history = list(rec.get("path_history", []))
        history += [{"path": p, "seen_at": _stamp(st.st_mtime)} for p, st, _ in files if p not in known]
        rec["path_history"] = history
        # sticky: once any copy has lived in the secure store, this content stays out
        rec["excluded"] = bool(rec.get("excluded")) or any("proj-securestore" in h["path"] for h in history)

        derived = {"embedding_model": model}
        for p, st, _ in files:
            if p in captions:
                derived.setdefault("caption", captions[p])
            s = scores.get(p, {})
            if "aesthetic_v2" in s:
                derived.setdefault("aesthetic", s["aesthetic_v2"])
            quality = _junk(_fresh(cleanup.get(p), st))
            if quality is not None:
                derived.setdefault("junk", quality)
            if "nsfw" in s or "nsfw_consensus" in s:      # the same number the service hides by
                derived.setdefault("nsfw", s.get("nsfw_consensus", s.get("nsfw")))
            pal = _fresh(color.get(p), st).get("palette")
            if pal:
                derived.setdefault("palette", pal)
            text = _fresh(ocr.get(p), st).get("text")
            if text:
                derived.setdefault("ocr", text)
            pct = _fresh(aidet.get(p), st).get("pct")
            if pct is not None:
                derived.setdefault("ai_likelihood", pct)
        rec.update(derived)

        first = files[0][0]
        dims, taken = looked[first]
        if dims:
            rec["width"], rec["height"] = dims
        if taken:
            rec["captured_at"], rec["capture_method"] = taken, "camera"
        came = next((s for p, _, _ in files if (s := source(p))), {})      # a copy may have lost it: then what was read before stays
        if came:
            for key in ("source_url", "source_image_url", "platform"):
                rec.pop(key, None)
            rec.update(came)
        drive = next((d for p, _, _ in files if (d := drive_id(p))), None)
        if drive:
            rec["drive_file_id"] = drive
            came = {**came, "drive_file_id": drive}
        rec["why"] = _merge_whys(rec.get("why", []), whys.get(iid, []))
        rec["board_ids"] = [b["board_id"] for b in reversed(boards) if iid in b["image_ids"]]
        if iid in use:
            rec["use"] = use[iid]
        rec.setdefault("capture_folder", Path(first).parent.name)
        cluster = next((cluster_of[p] for p, _, _ in files if p in cluster_of), None)
        if cluster:
            rec["cluster_id"] = cluster
        else:
            rec.pop("cluster_id", None)
        here = {p for p, _, _ in files}
        near = {by_path[m] for group in dupes.values() if here & set(group) for m in group if m in by_path}
        rec["related_image_ids"] = sorted(near - {iid})
        rec["provenance"] = {**rec.get("provenance", {}), **{k: "derived" for k in derived}, **{k: "harvested" for k in came}}
        records[iid] = rec

    out = [records[i] for i in sorted(records)]
    named = [r for r in out if r.get("why")]
    names = Names() if named else None
    if names and names.pages:               # without the wiki here, what was found before stays
        for rec in named:
            _tie(rec, links(rec["why"], names))
    return out, {"records": len(out), "seen": len(seen), "kept_unseen": len(out) - len(seen), "missing": missing,
                 "wiki_pages": names.pages if names else 0, "linked": sum(bool(r.get("links")) for r in out)}


def _tie(rec: dict, found: list[dict]) -> None:
    """note_ids and wiki_refs, and in `links` where each name stood. Only what a why or board note names (CEN-D138)."""
    for key in ("note_ids", "wiki_refs", "links"):
        rec.pop(key, None)
        rec["provenance"].pop(key, None)
    ties = {"note_ids": [x["ref"] for x in found if x["kind"] == "note"],
            "wiki_refs": [x["ref"] for x in found if x["kind"] == "wiki"]}
    ties = {k: list(dict.fromkeys(v)) for k, v in ties.items() if v}
    if found:
        rec.update(ties, links=found)
        rec["provenance"].update({k: "derived" for k in (*ties, "links")})


def write_records(paths, model: str, out, root: Path = MUSER_HOME) -> dict:
    out = Path(out)
    if said := refresh():
        print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {said}", file=sys.stderr, flush=True)
    previous = load_records(out) if out.exists() else []
    known = Known(root)
    records, stats = build_records(paths, model, previous, root, known)
    known.save()
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text("".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in records))
    tmp.replace(out)
    return stats


def replica_vectors(records_text: str, vectors: dict, known: Known | None = None) -> tuple[str, int]:
    """Vector JSONL for exactly the exported records. Returns (text, records with no vector)."""
    lines, missing = [], 0
    ident = (lambda p: image_id(known.look(p)[1])) if known else file_image_id
    for line in records_text.splitlines():
        rec = json.loads(line)
        for h in reversed(rec.get("path_history") or []):
            v = vectors.get(h.get("path"))
            # the path may hold different bytes by now; only use it if it still is this image
            if v is not None and os.path.exists(h["path"]) and ident(h["path"]) == rec["image_id"]:
                lines.append(json.dumps({"image_id": rec["image_id"], "model": rec.get("embedding_model"),
                                         "vector": [round(float(x), 6) for x in v]}, separators=(",", ":")))
                break
        else:
            missing += 1
    return "".join(l + "\n" for l in lines), missing
