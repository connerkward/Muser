"""The Mac's side of the hosted copy (CEN-76): send what changed, take away what is gone, fetch the feedback given there. Stdlib + PIL.

The library here stays the source of truth. The hosted copy (hosted/) can be deleted and filled again by the same command; only feedback,
boards and captures (a new image, or a why) are born there, and they are fetched first, before anything is sent.

What leaves the Mac: the image's id, a 320 px thumbnail, its vector, his notes, the caption, scores, date, the web address it was saved from and the NAME of its folder. Never a full
path, never an original, and nothing that was ever under proj-securestore (``build_replica`` checks that here once more).
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import struct
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from muser.feedback import Feedback
from muser.imagerecord import file_image_id, image_id
from muser.ingest import Whys, save_image, watched
from muser.paths import MUSER_HOME
from muser.replica import build_replica, load_records

FREE_NUMBERS = 5_000_000      # vector numbers Cloudflare Vectorize stores for free: 6,510 images of 768
ROWS, THUMB, SENDERS = 50, 320, 8


class HostedError(RuntimeError):
    pass


class Hosted:
    def __init__(self, url: str, token: str, tries: int = 4, wait: float = 1.0):
        self.url, self.token, self.tries, self.wait = url.rstrip("/"), token, tries, wait
        if not self.url.startswith("https://") and not self.url.startswith(("http://127.0.0.1", "http://localhost")):
            raise HostedError("the hosted copy is only talked to over https")

    def call(self, method: str, path: str, body=None, raw: bool = False):
        """The JSON answer, or with `raw` its bytes."""
        data = body if isinstance(body, (bytes, type(None))) else json.dumps(body, ensure_ascii=False).encode()
        for n in range(1, self.tries + 1):
            req = urllib.request.Request(self.url + path, data=data, method=method, headers={
                "authorization": f"Bearer {self.token}", "content-type": "application/json", "user-agent": "muser"})
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    return r.read() if raw else json.load(r)
            except urllib.error.HTTPError as e:
                said = e.read().decode(errors="replace")[:300]
                if e.code < 500 and e.code != 429 or n == self.tries:
                    raise HostedError(f"{method} {path.split('?')[0]}: {e.code} {said}") from None
            except OSError as e:
                if n == self.tries:
                    raise HostedError(f"{method} {path.split('?')[0]}: {e}") from None
            time.sleep(self.wait * 2 ** (n - 1))
        raise AssertionError


def row(rec: dict) -> dict:
    """What the hosted copy keeps of a record, with a digest that changes when any of it does."""
    history = rec.get("path_history") or []
    last = history[-1] if history else {}
    r = {"image_id": rec["image_id"], "folder": Path(last["path"].replace("\\", "/")).parent.name if last.get("path") else None,
         "day": (rec.get("captured_at") or last.get("seen_at") or "")[:10] or None, "caption": rec.get("caption"),
         "whys": [{k: w.get(k) for k in ("text", "at", "provenance")} for w in rec.get("why") or []],
         "cluster": rec.get("cluster_id"), "related": rec.get("related_image_ids") or [], "drive_file_id": rec.get("drive_file_id"),
         **{k: rec.get(k) for k in ("source_url", "platform", "junk", "nsfw", "aesthetic", "width", "height")}}
    return {**r, "digest": hashlib.sha256(json.dumps(r, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]}


def choose(records: list[dict], most: int) -> list[dict]:
    """The `most` images worth having along: first those with a note, a board or a use, then the newest."""
    def worth(r):
        said = bool(r.get("why") or r.get("board_ids") or (r.get("use") or {}).get("used"))
        return said, max((h.get("seen_at") or "" for h in r.get("path_history") or []), default=""), r["image_id"]
    return sorted(records, key=worth, reverse=True)[:most]


def thumbnail(rec: dict) -> bytes | None:
    """None if no file of the record still holds this image, or it cannot be read."""
    from PIL import Image, ImageOps
    for h in reversed(rec.get("path_history") or []):
        try:
            if file_image_id(h["path"]) != rec["image_id"]:
                continue
            with Image.open(h["path"]) as im:
                im = ImageOps.exif_transpose(im)
                im.thumbnail((THUMB, THUMB))
                out = io.BytesIO()
                im.convert("RGB").save(out, "WEBP", quality=70)
                return out.getvalue()
        except Exception:
            continue
    return None


def _floats(vector) -> bytes:
    return struct.pack(f"<{len(vector)}f", *vector)


def _cursor(root: Path) -> Path:
    return Path(root) / "hosted.json"


def _places(root: Path) -> dict:
    """{copy: {event, board: read up to here; sent: how many of our events it has}}. A rebuilt copy has a new name and starts from 0."""
    file = _cursor(root)
    return json.loads(file.read_text()) if file.exists() else {}


def _keep_place(root: Path, copy: str, **place) -> None:
    file, all_ = _cursor(root), _places(root)
    all_[copy] = {**all_.get(copy, {}), **place}
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps(all_))


def fetch(hosted: Hosted, copy: str, root: Path = MUSER_HOME) -> int:
    """Take in the feedback and boards made on the hosted copy."""
    at = {"event": 0, "board": 0, **_places(root).get(copy, {})}
    fb, new = Feedback(root), 0
    while True:
        box = hosted.call("GET", f"/push/outbox?event={at['event']}&board={at['board']}")
        if not box["events"] and not box["boards"]:
            return new
        boards = [{k: v for k, v in b.items() if k != "seq"} for b in box["boards"]]
        new += fb.adopt(box["events"], boards)
        at = {**at, "event": max([at["event"], *(e["seq"] for e in box["events"])]), "board": max([at["board"], *(b["seq"] for b in box["boards"])])}
        _keep_place(root, copy, event=at["event"], board=at["board"])


def take_captures(hosted: Hosted, root: Path = MUSER_HOME) -> dict:
    """Take in the images and whys given to the hosted copy. An image goes into the first watched folder, where the service finds it
    (muser/ingest.py); without such a folder it stays there and is counted in `captures_left`. In order, and each one is let go there
    only after it is safe here, so a run that stops halfway loses and doubles nothing."""
    from muser.records import Known
    whys, known = Whys(root), Known(root)
    folder = next((f for f in watched(root) if Path(f).is_dir()), None)
    taken, broken = 0, []
    while waiting := hosted.call("GET", "/push/captures")["captures"]:
        for c in waiting:
            image = {"image_id": c["image_id"], "path": None, "size": None}
            if c["has_image"] and not any(Path(p).is_file() for p in known.paths_of(c["image_id"])):
                if folder is None:
                    return {"captures": taken, "captures_left": hosted.call("GET", "/api/status")["captures_waiting"], "captures_broken": broken}
                data = hosted.call("GET", f"/push/capture/{c['seq']}", raw=True)
                try:
                    if image_id(data) != c["image_id"]:
                        raise ValueError("other bytes than were announced")
                    path = save_image(folder, data)
                    image.update(path=path, size=len(data))
                except ValueError:                         # it will never be an image; it must not hold up the rest
                    broken.append(c["image_id"])
            if c["why"]:
                whys.add(image, c["why"], c["provenance"], c["at"])
            hosted.call("POST", "/push/took", {"seq": c["seq"]})
            taken += 1
    return {"captures": taken, "captures_left": 0, "captures_broken": broken}


def publish(hosted: Hosted, index, model: str, *, root: Path = MUSER_HOME, **kw) -> dict:
    """Everything between this library and the hosted copy in one go: take in what was given there, renew the records, send what changed.
    What it writes stays in `root`: records.jsonl (keep it), replica.jsonl and replica-vectors.jsonl (made again each time)."""
    from muser.records import Known, replica_vectors, write_records
    from muser.replica import export_replica
    root = Path(root)
    copy = hosted.call("GET", "/push/state?after=~")["copy"]
    fetched = fetch(hosted, copy, root) if copy else 0
    took = take_captures(hosted, root)
    paths = index.paths(model)
    write_records(paths, model, root / "records.jsonl", root)
    export_replica(root / "records.jsonl", root / "replica.jsonl")
    text, _ = replica_vectors((root / "replica.jsonl").read_text(), index.vectors_for(model, paths), Known(root))
    (root / "replica-vectors.jsonl").write_text(text)
    s = sync(hosted, root / "replica.jsonl", root / "replica-vectors.jsonl", version=index.version, root=root, **kw)
    return {**s, "feedback_fetched": s["feedback_fetched"] + fetched, **took}


def sync(hosted: Hosted, replica, vectors, *, version=lambda model: None, most: int | None = None, allow_shrink: bool = False,
         root: Path = MUSER_HOME, embed=None) -> dict:
    """``embed(model name, phrases) -> vectors``: how the phrases asked over there get their vectors; without it they wait."""
    text, _ = build_replica(load_records(replica))
    records = {r["image_id"]: r for r in map(json.loads, text.splitlines())}
    vecs, models, size = {}, set(), 0
    with open(vectors, encoding="utf-8") as f:
        for line in f:
            v = json.loads(line)
            if v["image_id"] in records:
                vecs[v["image_id"]] = _floats(v["vector"])
                models.add(v["model"])
                size = len(v["vector"])
    if not vecs:
        raise HostedError("no exported image has a vector; run export-replica with --vectors first")
    if len(models) != 1:
        raise HostedError(f"the vectors come from more than one model: {sorted(map(str, models))}")
    model = models.pop()
    fits = FREE_NUMBERS // size
    chosen = {r["image_id"]: r for r in choose([records[i] for i in vecs], fits if most is None else most)}

    there, after, copy = {}, "", None
    while after is not None:
        page = hosted.call("GET", f"/push/state?after={after}")
        there.update(page["images"])
        after, copy = page["next"], page["copy"]
    fetched = fetch(hosted, copy, root) if copy else 0          # before anything is sent or refused
    gone = [i for i in there if i not in chosen]
    if len(gone) > max(20, len(there) // 2) and not allow_shrink:
        raise HostedError(f"{len(gone)} of the {len(there)} hosted images would go. Is the export whole? Then again with --allow-shrink")

    rows = [row(r) for r in chosen.values()]
    new = [r for r in rows if r["image_id"] not in there]
    changed = [r for r in rows if there.get(r["image_id"], r["digest"]) != r["digest"]]

    def picture(r) -> bool:
        data = thumbnail(chosen[r["image_id"]])
        if data:
            hosted.call("PUT", f"/push/thumb/{r['image_id']}", data)
        return bool(data)

    # thumbnail, vector, row, in that order: an image that has its row is complete, so a sync that stopped halfway just goes on
    without = 0
    with ThreadPoolExecutor(SENDERS) as pool:
        for n in range(0, len(new), ROWS):
            part = new[n:n + ROWS]
            without += sum(not ok for ok in pool.map(picture, part))
            hosted.call("POST", "/push/images", {"model": model, "rows": [
                {**r, "vector": base64.b64encode(vecs[r["image_id"]]).decode()} for r in part]})
    for n in range(0, len(changed), ROWS):
        hosted.call("POST", "/push/images", {"model": model, "rows": changed[n:n + ROWS]})
    for n in range(0, len(gone), 500):
        hosted.call("POST", "/push/delete", {"ids": gone[n:n + 500]})

    fb = Feedback(root)
    events, boards = fb.events(), fb.list_boards()
    keep = ("event_id", "image_id", "kind", "context_id", "at", "actor", "note")
    copy = copy or hosted.call("GET", "/push/state?after=~")["copy"]
    start = _places(root).get(copy, {}).get("sent", 0)
    todo = [{k: e.get(k) for k in keep} for e in events[start:] if e.get("event_id") and e.get("at")]
    for n in range(0, len(todo), 500):
        hosted.call("POST", "/push/feedback", {"events": todo[n:n + 500], "boards": []})
    for n in range(0, len(boards), 50):                # `files` holds paths: those stay here
        hosted.call("POST", "/push/feedback", {"events": [], "boards": [{**b, "files": {}} for b in boards[n:n + 50]]})
    _keep_place(root, copy, sent=len(events))

    phrases = 0
    while embed:                                       # the same call the search here makes for a phrase (service.py, /api/ancestors)
        asked = hosted.call("GET", "/push/phrases")["phrases"]
        if not asked:
            break
        made = [{"phrase": p, "vector": base64.b64encode(_floats(v)).decode()} for p, v in zip(asked, embed(model, asked), strict=True)]
        for n in range(0, len(made), ROWS):
            hosted.call("POST", "/push/phrases", {"model": model, "phrases": made[n:n + ROWS]})
        phrases += len(made)

    through = max((h.get("seen_at") or "" for r in chosen.values() for h in r.get("path_history") or []), default="")
    hosted.call("POST", "/push/done", {"index_version": str(version(model) or hashlib.sha256(text.encode()).hexdigest()[:12]), "indexed_through": through})
    return {"images": len(chosen), "new": len(new), "changed": len(changed), "deleted": len(gone), "without_thumbnail": without,
            "left_here": len(vecs) - len(chosen), "feedback_fetched": fetched, "phrases": phrases}
