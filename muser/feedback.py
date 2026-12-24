"""Feedback events and saved boards (CEN-77). Pure stdlib, local only.

An agent (or a person) works in a *context*: a project or session name. Per context it records which
images were ``seen``, ``used`` or ``rejected``, and saves the final selection as a board. Later searches
in the same context leave out what was rejected (or everything already seen).

- ``feedback.jsonl`` is append-only, one event per line; nothing here ever rewrites it.
- ``boards/<board_id>.json`` is written once and never changed, so a board reopens exactly as saved.

Images are keyed by ``image_id`` (the hash of the file's bytes, see ``imagerecord``), never by path, vector
or model: the records survive a model swap, a re-index and moved files. ``path`` and ``size`` are hints:
``size`` lets a search skip hashing files that cannot match, ``path`` is where to look first.
"""
from __future__ import annotations

import functools
import json
import os
import re
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

from .imagerecord import file_image_id
from .paths import MUSER_HOME

KINDS = ("seen", "used", "rejected")
EXCLUDE = ("rejected", "seen", "none")
_BOARD_ID = re.compile(r"board_[0-9a-f]{12}\Z")
_LOCK = threading.Lock()


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@functools.lru_cache(maxsize=50_000)
def _hashed(path: str, mtime_ns: int, size: int) -> str:
    return file_image_id(path)


def identify(path: str) -> dict:
    """{image_id, path, size} of a file. Raises OSError if it cannot be read."""
    st = os.stat(path)
    return {"image_id": _hashed(path, st.st_mtime_ns, st.st_size), "path": path, "size": st.st_size}


class Feedback:
    def __init__(self, root: Path = MUSER_HOME):
        self.file = Path(root) / "feedback.jsonl"
        self.boards = Path(root) / "boards"
        self._cache: tuple = (None, [], 0)

    # ---- events ------------------------------------------------------------
    def _load(self) -> tuple[list[dict], int]:
        """(events, unreadable lines). A torn or foreign line is counted, not hidden, and left in the file."""
        try:
            st = os.stat(self.file)
        except FileNotFoundError:
            return [], 0
        key = (st.st_mtime_ns, st.st_size)
        if self._cache[0] != key:
            events, bad = [], 0
            for line in self.file.read_text(encoding="utf-8", errors="replace").splitlines():
                if not line.strip():
                    continue
                try:
                    e = json.loads(line)
                    e["image_id"], e["kind"], e["context_id"]
                    events.append(e)
                except (ValueError, KeyError, TypeError):
                    bad += 1
            self._cache = (key, events, bad)
        return self._cache[1], self._cache[2]

    def events(self, context: str | None = None) -> list[dict]:
        return [e for e in self._load()[0] if context is None or e["context_id"] == context]

    def unreadable(self) -> int:
        return self._load()[1]

    def record(self, context: str, kind: str, images: list[dict], actor: str = "agent",
               note: str | None = None) -> list[dict]:
        """Append one event per image; `images` are `identify()` results."""
        context = _context(context)
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {', '.join(KINDS)}")
        at = _now()
        rows = [{"event_id": "ev_" + uuid.uuid4().hex, "image_id": i["image_id"], "kind": kind,
                 "context_id": context, "at": at, "actor": actor, "note": note,
                 "path": i.get("path"), "size": i.get("size")} for i in images]
        self._append(rows)
        return rows

    def _append(self, rows: list[dict]) -> None:
        if rows:
            data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()
            self.file.parent.mkdir(parents=True, exist_ok=True)
            with _LOCK, open(self.file, "ab+") as f:
                if f.tell():                       # a torn last line must not swallow this event
                    f.seek(-1, os.SEEK_END)
                    if f.read(1) != b"\n":
                        data = b"\n" + data
                f.write(data)
                f.flush()
                os.fsync(f.fileno())

    def adopt(self, events: list[dict], boards: list[dict]) -> int:
        """Keep events and boards that were made on the hosted copy (CEN-76), under their own ids. Again = nothing new."""
        have = {e.get("event_id") for e in self.events()}
        rows = [{k: e.get(k) for k in ("event_id", "image_id", "kind", "context_id", "at", "actor", "note")}
                for e in events if e["event_id"] not in have and e["kind"] in KINDS]
        self._append(rows)
        new = 0
        for b in boards:
            if _BOARD_ID.match(b["board_id"]) and self.board(b["board_id"]) is None:
                self._write_board(b)
                new += 1
        return len(rows) + new

    def excluded(self, context: str, what: str = "rejected") -> dict[str, int | None]:
        """{image_id: size} to leave out. The last of used/rejected wins, so marking a rejected image
        used brings it back; a later `seen` changes neither. `seen` = every image with any event here."""
        if what not in EXCLUDE:
            raise ValueError(f"exclude must be one of {', '.join(EXCLUDE)}")
        if what == "none":
            return {}
        last: dict[str, dict] = {}
        for e in self.events(_context(context)):
            if what == "seen" or e["kind"] != "seen":
                last[e["image_id"]] = e
        return {i: e.get("size") for i, e in last.items() if what == "seen" or e["kind"] == "rejected"}

    def drop(self, results: list[dict], excluded: dict[str, int | None]) -> list[dict]:
        """`results` without any whose image, or any grouped copy of it, is excluded."""
        if not excluded:
            return results
        sizes = set(excluded.values())

        def hit(path: str) -> bool:
            try:
                if None not in sizes and os.stat(path).st_size not in sizes:
                    return False
                return identify(path)["image_id"] in excluded
            except OSError:
                return False
        return [r for r in results if not any(hit(p) for p in {r["path"], *(r.get("dupes") or [])})]

    # ---- boards ------------------------------------------------------------
    def save_board(self, context: str, images: list[dict], *, title: str | None = None, seed: dict | None = None,
                   query: str | None = None, model: str | None = None, index_version: str | None = None,
                   actor: str = "agent") -> dict:
        """Save a selection in the given order. `images`: `identify()` results, each with an optional `why`."""
        context = _context(context)
        if not images:
            raise ValueError("a board needs at least one image")
        ids = [i["image_id"] for i in images]
        if len(set(ids)) != len(ids):
            raise ValueError("the same image is on the board twice")
        board = {"schema_version": 1, "board_id": "board_" + uuid.uuid4().hex[:12], "context_id": context,
                 "title": title, "seed": seed, "query": query, "model": model, "index_version": index_version,
                 "image_ids": ids, "why_notes": {i["image_id"]: i["why"] for i in images if i.get("why")},
                 "files": {i["image_id"]: {"path": i.get("path"), "size": i.get("size")} for i in images},
                 "created_at": _now(), "actor": actor}
        self._write_board(board)
        return board

    def _write_board(self, board: dict) -> None:
        self.boards.mkdir(parents=True, exist_ok=True)
        path = self.boards / f"{board['board_id']}.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(board, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, path)

    def board(self, board_id: str) -> dict | None:
        if not _BOARD_ID.match(board_id or ""):
            return None
        try:
            return json.loads((self.boards / f"{board_id}.json").read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None

    def list_boards(self, context: str | None = None) -> list[dict]:
        """Newest first."""
        found = [self.board(p.stem) for p in self.boards.glob("board_*.json")] if self.boards.is_dir() else []
        found = [b for b in found if b and (context is None or b["context_id"] == context)]
        return sorted(found, key=lambda b: (b["created_at"], b["board_id"]), reverse=True)

    def locate(self, board: dict, candidates=()) -> dict[str, str | None]:
        """Where each image of the board is now: {image_id: path or None}. A file that moved is found by its
        content among `candidates` (the indexed paths, or a function giving them); one whose bytes changed
        does not count as the same image."""
        out: dict[str, str | None] = {}
        for i in board["image_ids"]:
            p = board["files"].get(i, {}).get("path")
            try:
                out[i] = p if p and identify(p)["image_id"] == i else None
            except OSError:
                out[i] = None
        lost = {i: board["files"].get(i, {}).get("size") for i, p in out.items() if p is None}
        if lost:
            for p in candidates() if callable(candidates) else candidates:
                try:
                    if os.stat(p).st_size in lost.values() and (i := identify(p)["image_id"]) in lost:
                        out[i] = p
                        del lost[i]
                except OSError:
                    continue
                if not lost:
                    break
        return out


def _context(context: str) -> str:
    context = (context or "").strip()
    if not context:
        raise ValueError("a context (project or session name) is required")
    return context
