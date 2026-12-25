"""New saves become searchable by themselves, with the why that came with them (CEN-75). Pure stdlib.

`muser watch <folder>` once; from then on the running service looks through the folder every half minute. A new
image is taken in when it has stopped changing (a sync may still be writing it) and unless the same bytes are
already in the index. What lay there before the first look is the *backlog*: counted, never taken in unasked.

The why is one line of text. It comes from a text file with the image's name (``cat.jpg`` + ``cat.txt``) or from
an agent (``POST /api/capture``), and is kept per ``image_id`` in ``whys.jsonl``, append-only: nothing rewrites it,
and it survives moved files and a model swap.

This only ever adds to the index and never touches a file in the folder.
"""
from __future__ import annotations

import io
import json
import os
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from .ancestors import PRIVATE
from .feedback import identify
from .imagerecord import image_id
from .paths import MUSER_HOME

EVERY = 30          # seconds between looks (longer when a look itself takes long)
BATCH = 32          # images per turn, so a search or a manual index never waits long
WHY_MOST = 500      # a longer text file is a document, not a one-line why


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def look(folder: str, exts: set[str]) -> dict[str, tuple[int, int]]:
    """{path: (mtime_ns, size)} of the images under `folder`; no hidden, half-synced, conflict or private ones."""
    out: dict[str, tuple[int, int]] = {}
    todo = [str(Path(folder).expanduser().resolve())]
    if PRIVATE in Path(todo[0]).parts:
        return out
    while todo:
        try:
            entries = list(os.scandir(todo.pop()))
        except OSError:
            continue
        for e in entries:
            if e.name.startswith((".", "~")) or e.name == PRIVATE or "sync-conflict" in e.name:
                continue
            try:
                if e.is_dir(follow_symlinks=False):
                    todo.append(e.path)
                elif os.path.splitext(e.name)[1].lower() in exts and e.is_file():
                    st = e.stat()
                    out[e.path] = (st.st_mtime_ns, st.st_size)
            except OSError:
                continue
    return out


def watched(root: Path = MUSER_HOME) -> dict[str, dict]:
    """{folder: {since, backlog}}"""
    try:
        return json.loads((Path(root) / "watch.json").read_text(encoding="utf-8"))["folders"]
    except FileNotFoundError:
        return {}


def save_image(folder: str, data: bytes) -> str:
    """Put the bytes of an image into the folder, once. ValueError if they are not an image."""
    from PIL import Image
    try:
        with Image.open(io.BytesIO(data)) as im:
            ext = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp", "GIF": ".gif"}[im.format]
            im.verify()
    except Exception:
        raise ValueError("not a JPEG, PNG, WebP or GIF image") from None
    path = os.path.join(folder, f"{time.strftime('%Y-%m-%d')}-{image_id(data)[4:16]}{ext}")
    if not os.path.exists(path):
        tmp = os.path.join(folder, f".{uuid.uuid4().hex}.tmp")
        with open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
    return path


class Whys:
    """whys.jsonl: {image_id, text, at, provenance, path, size}, one line each."""

    def __init__(self, root: Path = MUSER_HOME):
        self.file = Path(root) / "whys.jsonl"
        self._lock = threading.Lock()

    def all(self) -> dict[str, list[dict]]:
        out: dict[str, list[dict]] = {}
        try:
            lines = self.file.read_text(encoding="utf-8", errors="replace").splitlines()
        except FileNotFoundError:
            return out
        for line in lines:
            try:
                w = json.loads(line)
                out.setdefault(w["image_id"], []).append(w)
            except (ValueError, KeyError, TypeError):
                continue                           # a torn line stays in the file
        return out

    def add(self, image: dict, text: str, provenance: str = "conner", at: str | None = None) -> bool:
        """Remember why. False when exactly that was said about this image before."""
        text = " ".join(text.split())
        if not text:
            return False
        with self._lock:
            if any(w["text"] == text for w in self.all().get(image["image_id"], [])):
                return False
            row = {"image_id": image["image_id"], "text": text, "at": at or _now(), "provenance": provenance,
                   "path": image.get("path"), "size": image.get("size")}
            self.file.parent.mkdir(parents=True, exist_ok=True)
            with open(self.file, "ab+") as f:
                if f.tell():
                    f.seek(-1, os.SEEK_END)
                    if f.read(1) != b"\n":
                        f.write(b"\n")
                f.write((json.dumps(row, ensure_ascii=False) + "\n").encode())
                f.flush()
                os.fsync(f.fileno())
        return True


def why_beside(path: str) -> str | None:
    """The text of cat.txt or cat.jpg.txt beside cat.jpg, if it is short enough to be a why."""
    for p in (os.path.splitext(path)[0] + ".txt", path + ".txt"):
        try:
            if os.path.getsize(p) <= WHY_MOST * 4:
                text = Path(p).read_text(encoding="utf-8-sig", errors="replace").strip()
                if text and len(text) <= WHY_MOST:
                    return text
        except OSError:
            continue
    return None


class Ingest:
    """`turn()` is one look; the service calls it from one thread.

    indexed() → {path: size}; add(paths) embeds and stores them. A file that is still missing from indexed()
    afterwards could not be read: it is reported and left alone until it changes.
    """

    def __init__(self, exts, indexed, add, root: Path = MUSER_HOME):
        self.exts, self.indexed, self.add = set(exts), indexed, add
        self.file = Path(root) / "watch.json"
        self.whys = Whys(root)
        self._lock = threading.Lock()
        self._before: dict[str, tuple[int, int]] = {}
        self._failed: dict[str, tuple[int, int]] = {}
        self._why_seen: dict[str, int] = {}
        self._copies: set[str] = set()
        self._waiting = 0
        self._last: dict = {"look": None, "added": None, "added_at": None, "error": None}

    # ---- which folders -----------------------------------------------------
    def folders(self) -> dict[str, dict]:
        return watched(self.file.parent)

    def _save(self, folders: dict) -> None:
        self.file.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.file.with_suffix(".tmp")
        tmp.write_text(json.dumps({"folders": folders}, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(self.file)

    def watch(self, folder: str) -> dict:
        """Watch a folder from now on. What is in it and not indexed yet becomes the backlog."""
        f = str(Path(folder).expanduser().resolve())
        if not os.path.isdir(f):
            raise ValueError(f"not a folder: {f}")
        if PRIVATE in Path(f).parts:
            raise ValueError(f"{PRIVATE} is never indexed")
        with self._lock:
            folders = self.folders()
            if f not in folders:
                have = self.indexed()
                folders[f] = {"since": _now(), "backlog": sorted(p for p in look(f, self.exts) if p not in have)}
                self._save(folders)
        return self.health()

    def unwatch(self, folder: str) -> dict:
        with self._lock:
            folders = self.folders()
            if folders.pop(str(Path(folder).expanduser().resolve()), None) is None:
                raise ValueError(f"not watched: {folder}")
            self._save(folders)
        return self.health()

    # ---- one look ----------------------------------------------------------
    def turn(self) -> int:
        """Take in what is new and settled. Returns how many images were added."""
        with self._lock:
            folders = self.folders()
        if not folders:
            return 0
        have, now, old = self.indexed(), {}, set()
        for f, about in folders.items():
            now.update(look(f, self.exts))
            old.update(about["backlog"])
        sizes: dict[int, list[str]] = {}
        for p, size in have.items():
            sizes.setdefault(size, []).append(p)
        ready, waiting, copies = [], 0, set()
        for p, stamp in now.items():
            if p in old or p in have or self._failed.get(p) == stamp:
                continue
            if self._before.get(p) != stamp or stamp[1] == 0:
                waiting += 1                       # new or still being written: next time
            elif self._is_copy(p, sizes.get(stamp[1], []) + [r for r in ready if now[r][1] == stamp[1]]):
                copies.add(p)
            else:
                ready.append(p)
        self._before, self._copies = now, copies
        ready.sort(key=lambda p: -now[p][0])       # newest first
        batch, added = ready[:BATCH], 0
        self._waiting = waiting + len(ready)
        if batch:
            self.add(batch)
            have = self.indexed()
            for p in batch:
                if p in have:
                    added += 1
                else:
                    self._failed[p] = now[p]
            self._waiting -= len(batch)
        for p in now:
            if p not in old and (p in have or p in copies):
                self._read_why(p)
        self._last.update(look=_now(), error=None)
        if added:
            self._last.update(added=added, added_at=self._last["look"])
        return added

    @staticmethod
    def _is_copy(path: str, others: list[str]) -> bool:
        def ident(p):
            try:
                return identify(p)["image_id"]
            except OSError:
                return None
        return bool(others) and (me := ident(path)) is not None and any(ident(o) == me for o in others)

    def _read_why(self, path: str) -> None:
        text = why_beside(path)
        if text and self._why_seen.get(path) != hash(text):
            try:
                self.whys.add(identify(path), text)
                self._why_seen[path] = hash(text)
            except OSError:
                pass                               # gone or locked: next look

    def run(self, every: float = EVERY) -> None:
        while True:
            t = time.monotonic()
            try:
                more = self.turn() >= BATCH
            except Exception as e:                 # shown in health, tried again
                self._last.update(look=_now(), error=f"{type(e).__name__}: {e}")
                more = False
            time.sleep(1 if more else max(every, 10 * (time.monotonic() - t)))

    # ---- for agents --------------------------------------------------------
    def health(self) -> dict:
        folders = self.folders()
        missing = [f for f in folders if not os.path.isdir(f)]
        state = ("off" if not folders else "error" if self._last["error"] or missing else
                 "starting" if self._last["look"] is None else "behind" if self._waiting else "up_to_date")
        return {"state": state, "waiting": self._waiting, "last_look": self._last["look"],
                "last_added": self._last["added_at"], "error": self._last["error"], "missing_folders": missing,
                "failed": sorted(self._failed), "copies_skipped": len(self._copies),
                "folders": [{"folder": f, "since": a["since"], "backlog": len(a["backlog"])} for f, a in folders.items()]}
