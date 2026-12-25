"""Muser MCP server — search your indexed images from inside Claude / agents.

This is a THIN HTTP CLIENT of the embedded Muser service (`muser serve`, see
``muser/service.py``). The service holds the embedding model WARM and owns the
LanceDB index; this process never loads a model. If the service isn't already
listening on http://127.0.0.1:7777 we auto-spawn it (detached) and wait until
``GET /api/status`` responds — mirroring the pattern the CLI uses.

Tools
-----
- ``search_images(query, k=24, folder=None)`` — semantic image search, optionally
  scoped to images under ``folder``. Returns a text ranking (path, name, score)
  plus one base64 JPEG thumbnail per hit as image content, so any host that
  renders ImageContent (Claude Desktop, etc.) shows a gallery.
- ``find_ancestors(text | image_path | image_base64 | image_id)`` — a seed in, about nine of one's own
  images out, without copies or junk, each with its id, folder, date and notes (``muser/ancestors.py``).
- ``find_text(words)`` — images that have these words written in them (``muser/ocr.py``).
- ``image_record(image_id | image_path)`` — everything known about one image, each field with its source.
- ``save_image(image_path | image_base64, why)`` — keep an image and one line on why, searchable at once
  (``muser/ingest.py``).
- ``record_feedback(context, kind, paths)`` / ``save_board(context, images)`` /
  ``open_board(board_id)`` / ``list_boards(context=None)`` — what was seen, used or rejected in a
  project, and its saved selections (``muser/feedback.py``). A search given the same ``context``
  leaves rejected images out.
- ``index_folder(folder, recursive=True)`` — index a folder into the live index.
- ``index_info()`` — model, indexed count, db path, available models.

Run
---
- ``muser-mcp``            → stdio transport (default; for Claude Desktop / agents)
- ``muser-mcp --http``     → streamable-http transport on http://127.0.0.1:8000/mcp

UI / "MCP app" path (researched 2026-05, NOT shipped here, intentionally)
------------------------------------------------------------------------
The original prototype (``legacy-ts/src/server.ts``) rendered an interactive
gallery via ``@modelcontextprotocol/ext-apps`` (a ``ui://`` HTML resource the
host loads in a sandboxed iframe). That ext-apps / Apps-SDK UI story is still
TS-first. The Python port (``mcp-ui`` on PyPI) is v0.1.2 and self-classified
"Development Status :: 3 - Alpha" — too immature to depend on. Rather than force
it, we return base64 ImageContent thumbnails, which mature hosts render directly
as a result gallery with zero extra deps. When the Python apps-UI SDK stabilizes,
add a ``ui://muser/search.html`` resource (reuse ``muser/web/app.html``) and tag
``search_images`` with ``_meta={"ui": {"resourceUri": ...}}`` — the structured
results this tool already returns are the exact shape that UI would consume.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

from mcp.server.fastmcp import FastMCP, Image

SERVICE_URL = os.environ.get("MUSER_SERVICE_URL", "http://127.0.0.1:7777")
_SPAWN_TIMEOUT = 120.0  # first start loads the model; can take a while
INDEX_WAIT = 45.0      # MCP clients give up on a call after 60 s by default (the SDK's request timeout); answer before that

mcp = FastMCP("muser")


# --------------------------------------------------------------------------- #
# Thin HTTP client of the embedded service (muser/service.py)
# --------------------------------------------------------------------------- #
def _get(path: str, timeout: float = 30.0) -> bytes:
    with urllib.request.urlopen(f"{SERVICE_URL}{path}", timeout=timeout) as r:
        return r.read()


def _get_json(path: str, timeout: float = 30.0):
    import json

    return json.loads(_get(path, timeout))


def _post_json(path: str, payload: dict, timeout: float = 600.0):
    import json

    data = json.dumps(payload).encode()
    req = urllib.request.Request(
        f"{SERVICE_URL}{path}", data=data, headers={"content-type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def _service_up() -> bool:
    try:
        _get_json("/api/status", timeout=2.0)
        return True
    except Exception:
        return False


def ensure_service() -> None:
    """Auto-spawn `muser serve` (detached) if the embedded service is down."""
    if _service_up():
        return
    # Spawn the service detached so it outlives this MCP process. start_new_session
    # (setsid) is POSIX-only; on Windows use process-group + DETACHED_PROCESS flags so
    # the child isn't torn down with the MCP host (e.g. Claude Desktop) on exit.
    kwargs: dict = dict(
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        stdin=subprocess.DEVNULL,
    )
    if os.name == "posix":
        kwargs["start_new_session"] = True
    else:
        kwargs["creationflags"] = (
            subprocess.CREATE_NEW_PROCESS_GROUP | getattr(subprocess, "DETACHED_PROCESS", 0x00000008)
        )
    subprocess.Popen([sys.executable, "-c", "from muser.service import serve; serve()"], **kwargs)
    deadline = time.time() + _SPAWN_TIMEOUT
    while time.time() < deadline:
        if _service_up():
            return
        time.sleep(0.5)
    raise RuntimeError(
        f"muser service did not become ready at {SERVICE_URL} within "
        f"{_SPAWN_TIMEOUT:.0f}s (model load may have failed)."
    )


# --------------------------------------------------------------------------- #
# Tools
# --------------------------------------------------------------------------- #
@mcp.tool()
def search_images(query: str, k: int = 24, folder: str | None = None,
                  context: str | None = None, exclude: str = "rejected") -> list:
    """Semantic image search over the indexed library.

    Finds images matching a natural-language description (e.g. "a diagram",
    "person on a snowy mountain") using the warm embedding model in the Muser
    service. Images whose saved why or board note has all the words of the query
    come first and say so ("found by its note"). Returns a ranked text list (path, name, score 0-1) followed by a
    base64 JPEG thumbnail of each hit, so the host can render a result gallery.

    Args:
        query: Natural-language description of the image to find.
        k: Number of results to return (default 24).
        folder: Optional absolute path — limit results to images under this
            directory (any depth). Omit to search the whole library.
        context: Project or session name. Results then leave out images rejected
            in it (see record_feedback), and what is returned is remembered as seen.
        exclude: With a context: "rejected" (default), "seen" or "none".
    """
    ensure_service()
    params = {"q": query, "k": k}
    if folder:
        params["folder"] = folder
    if context:
        params.update(context=context, exclude=exclude)
    data = _get_json(f"/api/search?{urllib.parse.urlencode(params)}")
    results = data.get("results", [])

    if not results:
        where = f" under {folder}" if folder else ""
        if context and exclude != "none":
            return [f'No matches left for "{query}"{where} after leaving out what was {exclude} in "{context}". '
                    'Try other words, or exclude="none".']
        return [f'No matches for "{query}"{where}. Is the library indexed for the current model?' + _not_yet()]

    scope = f" in {folder}" if folder else ""
    lines = [f'Top {len(results)} matches for "{query}"{scope} (model: {data.get("model")}):']
    content: list = []
    for i, h in enumerate(results, 1):
        lines.append(f'{i}. {h["name"]}  —  {h["score"]:.3f}\n   {h["path"]}')
        if w := h.get("found_why"):
            lines.append(f'   found by its note ({w["provenance"]}, {w["at"][:10]}): {w["text"]}')
    content.append("\n".join(lines))

    if context:
        try:
            _post_json("/api/feedback", {"context": context, "kind": "seen", "paths": [h["path"] for h in results]})
        except Exception:
            pass  # never lose a search over its bookkeeping
    return content + _thumbs(results)


def _thumbs(results: list[dict]) -> list:
    """One thumbnail per hit as image content (rendered by capable hosts)."""
    content: list = []
    for h in results:
        try:
            tp = urllib.parse.urlencode({"path": h["path"], "size": 260})
            jpeg = _get(f"/api/thumb?{tp}", timeout=15.0)
            content.append(Image(data=jpeg, format="jpeg"))
        except Exception:
            # Skip thumbnails that fail to render; text result still stands.
            continue
    return content


@mcp.tool()
def find_ancestors(text: str | None = None, image_path: str | None = None, image_base64: str | None = None,
                   image_id: str | None = None, k: int = 9, folder: str | None = None, context: str | None = None,
                   exclude: str = "rejected", min_aesthetic: float | None = None) -> list:
    """Find what in the user's own library a new image or idea descends from, ready for a board.

    Give exactly one seed. Returns about nine images, nearest first, without copies, junk or
    NSFW, each with its stable id, file, folder, date and any note on why it was picked before,
    plus a thumbnail. One call is enough: do not vary the query. Save the choice with save_board.

    Args:
        text: A phrase.
        image_path: An image file on this machine.
        image_base64: The bytes of a new image, e.g. a fresh Pinterest save.
        image_id: An image from an earlier answer or board ("img_...").
        k: How many (default 9).
        folder: Only images under this directory.
        context: Project or session name: leaves out images rejected in it and remembers these as seen.
        exclude: With a context: "rejected" (default), "seen" or "none".
        min_aesthetic: Leave out images scored below this (aesthetic_v2).
    """
    ensure_service()
    body = {"text": text, "path": image_path, "image_b64": image_base64, "image_id": image_id, "k": k,
            "folder": folder, "context": context, "exclude": exclude, "min_aesthetic": min_aesthetic}
    try:
        a = _post_json("/api/ancestors", body)
    except urllib.error.HTTPError as e:
        return [f"Muser refused: {e.read().decode(errors='replace')}"]
    left = ", ".join(f"{n} {why}" for why, n in a["left_out"].items())
    if a["status"] == "not_yet_indexed":
        return ["Nothing is indexed yet for the current model. Run index_folder first."]
    if a["status"] == "empty":
        return ["Searched, but nothing is left to show" + (f" (left out: {left})." if left else ".") + _not_yet()]
    lines = [f'{len(a["results"])} ancestors' + (f" (left out: {left})" if left else "")]
    for i, r in enumerate(a["results"], 1):
        lines.append(f'{i}. {r["image_id"]} · {r["score"]:.3f} · {r["file_date"]} · {r["path"]}')
        lines += [f'   why ({w["provenance"]}, {w["at"][:10]}): {w["text"]}' for w in r["why"]]
        c = r["card"]
        if c["inferred"]:
            lines.append(f'   {c["inferred"]}')
        if c["source"]:
            lines.append(f'   saved from: {c["source"]["source_url"]}')
        lines.append(f'   now: {c["now"]}' + (f'. Connects: {c["tie"]}' if c["tie"] else ""))
        if r["caption"]:
            lines.append(f'   caption (derived): {r["caption"]["text"]}')
    if context:
        try:
            _post_json("/api/feedback", {"context": context, "kind": "seen", "paths": [r["path"] for r in a["results"]]})
        except Exception:
            pass  # never lose a search over its bookkeeping
    return ["\n".join(lines)] + _thumbs(a["results"])


def _not_yet() -> str:
    """What an empty answer may be missing: new files that are not searchable yet, or trouble with the folder."""
    try:
        i = _get_json("/api/ingest")
    except Exception:
        return ""
    if i["state"] == "behind":
        return f' {i["waiting"]} new files are not indexed yet: try again in a minute.'
    if i["state"] == "error":
        return f' New files are not coming in: {i["error"] or "missing folder " + ", ".join(i["missing_folders"])}.'
    return ""


@mcp.tool()
def find_text(words: str, k: int = 24, folder: str | None = None) -> list:
    """Images that have these words written in them: posters, screenshots, book pages. Exact words, not meaning.

    Machine-read text can be wrong, and only images that were read are found; the answer says how many that is.
    """
    ensure_service()
    q = {"q": words, "k": max(1, min(k, 60)), **({"folder": folder} if folder else {})}
    a = _get_json("/api/ocr?" + urllib.parse.urlencode(q))
    head = f'{len(a["results"])} found; {a["read"]} of {a["indexed"]} images have been read' + (
        "" if a["read"] else " (the user can run `muser ocr`)")
    return ["\n".join([head, *(f'{i}. {r["path"]}\n   {r["line"]}' for i, r in enumerate(a["results"], 1))])] + _thumbs(a["results"][:24])


@mcp.tool()
def image_record(image_id: str | None = None, image_path: str | None = None) -> str:
    """Everything known about one image, as JSON: ids, where it was, every why, boards, use, derived scores.

    `provenance` says where each field comes from; a "derived" caption or score is never Conner's own thought.
    """
    ensure_service()
    q = {k: v for k, v in (("image_id", image_id), ("path", image_path)) if v}
    try:
        return json.dumps(_get_json("/api/record?" + urllib.parse.urlencode(q)), ensure_ascii=False, indent=1)
    except urllib.error.HTTPError as e:
        return f"Muser refused: {e.read().decode(errors='replace')}"


@mcp.tool()
def save_image(image_path: str | None = None, image_base64: str | None = None, why: str | None = None,
               why_by: str = "agent") -> str:
    """Keep an image in the library, with one line on why. It can be found at once.

    Args:
        image_path: An image already on this machine; it stays where it is.
        image_base64: The bytes of an image; it is saved into the watched folder.
        why: One line on what it is kept for.
        why_by: "conner" when these are Conner's own words, else "agent".
    """
    ensure_service()
    try:
        r = _post_json("/api/capture", {"path": image_path, "image_b64": image_base64, "why": why, "actor": why_by})
    except urllib.error.HTTPError as e:
        return f"Muser refused: {e.read().decode(errors='replace')}"
    return f'Saved {r["image_id"]} · {r["path"]}' + "".join(f'\n  why ({w["provenance"]}): {w["text"]}' for w in r["why"])


@mcp.tool()
def record_feedback(context: str, kind: str, paths: list[str], note: str | None = None) -> str:
    """Remember that images were used or rejected in a project.

    Later searches with the same context do not bring rejected ones back. The last
    word wins: marking a rejected image "used" brings it back.

    Args:
        context: Project or session name, the same one given to the searches.
        kind: "used", "rejected" or "seen".
        paths: Image paths as returned by a search.
        note: Why.
    """
    ensure_service()
    r = _post_json("/api/feedback", {"context": context, "kind": kind, "paths": paths, "note": note})
    return f'Recorded {r["recorded"]} image(s) as {kind} in "{context}".'


@mcp.tool()
def save_board(context: str, images: list[dict], title: str | None = None, query: str | None = None,
               seed_path: str | None = None) -> str:
    """Save a final selection as a board that never changes and can be cited by its id.

    Its images are recorded as used.

    Args:
        context: Project or session name.
        images: In board order, each {"path": ..., "why": why it was picked (optional)}.
        title: Name of the board.
        query: The text that was searched for.
        seed_path: The image that was searched from, if any.
    """
    ensure_service()
    b = _post_json("/api/boards", {"context": context, "images": images, "title": title,
                                   "query": query, "seed_path": seed_path})
    return f'Saved {b["board_id"]} ({len(b["image_ids"])} images).'


@mcp.tool()
def open_board(board_id: str) -> list:
    """Open a saved board exactly as it was saved, with thumbnails. Find its id with list_boards."""
    import json

    ensure_service()
    b = _get_json(f"/api/boards/{urllib.parse.quote(board_id, safe='')}")
    lines = [json.dumps(b["board"], indent=2, ensure_ascii=False)]
    lines += [f'{i}. {h["path"]}' + (f' ({h["why"]})' if h["why"] else "") for i, h in enumerate(b["results"], 1)]
    if b["missing"]:
        lines.append("Not found on disk any more: " + ", ".join(b["missing"]))
    return ["\n".join(lines)] + _thumbs(b["results"])


@mcp.tool()
def list_boards(context: str | None = None) -> str:
    """List saved boards, newest first; give a context for one project's only."""
    ensure_service()
    q = "?" + urllib.parse.urlencode({"context": context}) if context else ""
    boards = _get_json(f"/api/boards{q}")["boards"]
    return "\n".join(f'{b["board_id"]} · {b["context_id"]} · {b["title"] or "(untitled)"} · {b["created_at"]} · '
                     f'{len(b["image_ids"])} images' for b in boards) or "No boards saved."


@mcp.tool()
def index_folder(folder: str, recursive: bool = True) -> str:
    """Index a folder of images into the live Muser index.

    Adds/updates the folder's images (incremental by mtime) so they become
    searchable with `search_images`. Heavy work runs in the warm service.

    Args:
        folder: Absolute path to the image folder to index.
        recursive: Descend into subfolders (default True).
    """
    ensure_service()
    from .indexjob import follow

    try:
        job = _post_json("/api/index", {"folder": folder, "recursive": recursive})
        r = follow(lambda: _get_json("/api/status"), job["folder"], at_most=INDEX_WAIT)
    except urllib.error.HTTPError as e:             # not a folder, or the service is busy with another job
        return f"Not indexed: {json.load(e).get('detail', e)}"
    except RuntimeError as e:
        return f"Indexing {folder} failed: {e}"
    if r is None:
        t = _get_json("/api/status").get("task") or {}
        return (f'Still indexing {folder}: {t.get("done", 0)} of {t.get("total", 0)}. It goes on by itself; index_info shows the count.'
                if t.get("kind") == "indexing" else f"Indexed {folder}. index_info shows how many images are searchable.")
    return (
        f'Indexed {folder}: +{r["added"]} added, {r["updated"]} updated, '
        f'{r["removed"]} removed. {r["total"]} images now searchable.'
    )


@mcp.tool()
def index_info() -> str:
    """Report the current model, indexed image count, db path, and models available."""
    ensure_service()
    s = _get_json("/api/status")
    models = ", ".join(s.get("models", []))
    i = s.get("ingest") or {}
    watch = ", ".join(f["folder"] for f in i.get("folders", [])) or "no folder (muser watch <folder>)"
    return (
        f'Model: {s.get("model")}\n'
        f'Indexed images (this model): {s.get("indexed")}\n'
        f'New files: {i.get("state")}, {i.get("waiting", 0)} waiting, {len(i.get("failed", []))} unreadable, '
        f'last look {i.get("last_look")}; watching {watch}{_not_yet()}\n'
        f'DB: {s.get("db")}\n'
        f'Available models: {models}'
    )


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def main() -> None:
    parser = argparse.ArgumentParser(description="Muser MCP server (thin client of `muser serve`).")
    parser.add_argument(
        "--http", action="store_true", help="Serve over streamable-http instead of stdio."
    )
    args = parser.parse_args()
    mcp.run(transport="streamable-http" if args.http else "stdio")


if __name__ == "__main__":
    main()
