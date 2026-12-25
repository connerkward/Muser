"""What an image's card says (CEN-79): why it was saved, from where, what it connects to, why it shows now.

Pure functions over what is already stored. Conner's own words are quoted as they are and named as his; anything
worked out here from dates and folders is called an inference and never fills the place of a missing why.
"""
from __future__ import annotations

import os
import re

_SMALL = frozenset("the and for with that this from are was not but his her its our your have has all any out into "
                   "very more some just like".split())


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"\w{3,}", (text or "").lower()) if w not in _SMALL}


def all_whys(whys: dict[str, list[dict]], boards: list[dict]) -> dict[str, list[dict]]:
    """{image_id: [{text, at, provenance, board_id}]}, oldest first: capture whys and the notes on saved boards."""
    out: dict[str, list[dict]] = {}
    for i, ws in whys.items():
        for w in ws:
            out.setdefault(i, []).append({"text": w["text"], "at": w["at"], "provenance": w["provenance"], "board_id": None})
    for b in boards:
        for i, text in b["why_notes"].items():
            out.setdefault(i, []).append({"text": text, "at": b["created_at"], "board_id": b["board_id"],
                                          "provenance": "conner" if b["actor"] == "conner" else "agent"})
    for ws in out.values():
        ws.sort(key=lambda w: w["at"])
    return out


def find_whys(query: str, whys: dict[str, list[dict]], without: list[str] = ()) -> list[tuple[str, dict]]:
    """[(image_id, the note)] where one note has every word of the query, at the start of a word; Conner's own words first, then the newest.
    Small words do not count. A note that also has all the words of a phrase in `without` is left out. `whys`: from `all_whys`."""
    def terms(text):
        return [w.removesuffix("s") if len(w) > 3 else w for w in re.findall(r"\w+", text.casefold())
                if (len(w) > 2 or not w.isascii()) and w not in _SMALL]

    def has(ws, note):
        return bool(ws) and all(re.search((r"(?<!\w)" if w.isascii() else "") + re.escape(w), note) for w in ws)   # Chinese has no gaps
    asked, no = terms(query), [terms(t) for t in without]
    found = []
    for i, ws in whys.items():
        hits = [w for w in ws if has(asked, w["text"].casefold()) and not any(has(n, w["text"].casefold()) for n in no)]
        if hits:
            found.append((i, max(hits, key=lambda w: (w["provenance"] == "conner", w["at"]))))
    return sorted(found, key=lambda x: (x[1]["provenance"] == "conner", x[1]["at"], x[0]), reverse=True)


def use_history(events: list[dict]) -> dict[str, dict]:
    """{image_id: {seen, used, rejected, last_surfaced, used_in, rejected_in}} from the feedback events."""
    out: dict[str, dict] = {}
    for e in events:
        u = out.setdefault(e["image_id"], {"seen": 0, "used": 0, "rejected": 0, "last_surfaced": None,
                                           "used_in": [], "rejected_in": []})
        u[e["kind"]] += 1
        u["last_surfaced"] = max(u["last_surfaced"] or "", e["at"])
        where = u.get(e["kind"] + "_in")
        if where is not None and e["context_id"] not in where:
            where.append(e["context_id"])
    return out


def same_day(stamps: dict[str, float]) -> dict[tuple[str, int], int]:
    """How many images each (folder, day) got. `stamps`: {path: mtime in ms}."""
    out: dict[tuple[str, int], int] = {}
    for p, ms in stamps.items():
        key = (os.path.dirname(p), int(ms // 86_400_000))
        out[key] = out.get(key, 0) + 1
    return out


def card(r: dict, *, whys: list[dict], boards: list[dict], use: dict | None, day: dict[tuple[str, int], int],
         seed_text: str | None = None, seed_cluster: str | None = None, cluster: str | None = None, source: dict | None = None) -> dict:
    """`r` is one ancestor (path, image_id, score, folder, file_date). `whys`, `boards` and `use` are this image's."""
    his = [w for w in whys if w["provenance"] == "conner"]
    first = (his or whys or [None])[0]
    where = os.path.basename(r["folder"]) or r["folder"]
    inferred = None
    if first is None:
        try:
            n = day.get((os.path.dirname(r["path"]), int(os.stat(r["path"]).st_mtime * 1000 // 86_400_000)), 1) - 1
        except OSError:
            n = 0
        inferred = f"inference: no why was saved. File dated {r['file_date']}, in {where}" + (
            f", with {n} other{'s' if n > 1 else ''} that day" if n > 0 else "")
    match = sorted(_words(seed_text) & set().union(*(_words(w["text"]) for w in whys))) if seed_text and whys else []
    same = bool(cluster) and cluster == seed_cluster
    now = ["found by the words of its note" if r.get("found_by") == "why" else f"close to the seed ({r['score']:.2f})"]
    if match:
        now.append("the note says " + ", ".join(f'"{w}"' for w in match))
    if same:
        now.append(f"same group as the seed ({cluster})")
    last = (use or {}).get("last_surfaced")
    now.append(f"last shown {last[:10]}" if last else "not shown before")
    if boards:
        b = boards[0]
        tie = f'on the board "{b["title"] or b["context_id"]}" ({b["created_at"][:10]})'
    elif (use or {}).get("used_in"):
        tie = f"used in {use['used_in'][-1]}"
    elif cluster:
        tie = f"in the group {cluster}"
    else:
        tie = None
    return {"why": first and first["text"], "why_by": first and first["provenance"], "why_at": first and first["at"][:10],
            "inferred": inferred, "from": where, "source": source or None, "date": r["file_date"], "now": "; ".join(now), "tie": tie,
            "explain": {"seed_similarity": r["score"], "why_match": match, "same_cluster": same, "last_surfaced": last}}
