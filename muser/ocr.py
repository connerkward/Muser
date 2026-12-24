"""The text inside an image (CEN-79): posters, screenshots, book pages. Local, nothing is uploaded.

macOS reads it with Apple's Vision; other systems with the ``tesseract`` program, when it is installed. Kept in ``~/.muser/ocr.json``
(`facets.Sidecar`), one entry per file; an empty ``text`` means it was read and has none. Machine-read, so ``derived``: it can be wrong,
and it never counts as a note. Images under ``proj-securestore`` are never read.
"""
from __future__ import annotations

import csv
import io
import os
import re
import shutil
import subprocess
import sys

from .ancestors import private
from .facets import Sidecar

_SIDE = Sidecar("ocr")
VERSION = 1
MAX_SIDE, MAX_CHARS = 3000, 4000


def backend() -> str | None:
    if sys.platform == "darwin":
        try:
            import Vision  # noqa: F401
            return "vision"
        except ImportError:
            pass
    return "tesseract" if shutil.which("tesseract") else None


def _png(path: str) -> bytes:
    """Upright pixels at a bounded size: the same input for both readers, whatever the file format."""
    from PIL import Image, ImageOps
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        if im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info:      # dark text on nothing must not become dark on black
            im = im.convert("RGBA")
            im = Image.alpha_composite(Image.new("RGBA", im.size, "white"), im)
        im = im.convert("RGB")
        im.thumbnail((MAX_SIDE, MAX_SIDE))
        out = io.BytesIO()
        im.save(out, "PNG", compress_level=1)
        return out.getvalue()


def _vision(png: bytes) -> list[str]:
    import objc
    import Vision
    from Foundation import NSData
    with objc.autorelease_pool():
        ask = Vision.VNRecognizeTextRequest.alloc().init()
        ask.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
        ask.setUsesLanguageCorrection_(True)
        if ask.respondsToSelector_("setAutomaticallyDetectsLanguage:"):       # macOS 13 and later
            ask.setAutomaticallyDetectsLanguage_(True)
        handler = Vision.VNImageRequestHandler.alloc().initWithData_options_(NSData.dataWithBytes_length_(png, len(png)), None)
        ok, err = handler.performRequests_error_([ask], None)
        if not ok:
            raise RuntimeError(f"Vision: {err}")
        best = [o.topCandidates_(1) for o in ask.results() or []]
        return [str(c[0].string()) for c in best if c and c[0].confidence() >= 0.5]


def _tesseract(png: bytes) -> list[str]:
    got = subprocess.run(["tesseract", "-", "-", "--psm", "11", "tsv"], input=png, capture_output=True, timeout=120, check=True,
                         env={**os.environ, "OMP_THREAD_LIMIT": "1"})        # two at once fight over the cores otherwise
    lines: dict[tuple, list[str]] = {}
    for r in csv.DictReader(io.StringIO(got.stdout.decode("utf-8", "replace")), delimiter="\t", quoting=csv.QUOTE_NONE):
        if r["text"] and r["text"].strip() and float(r["conf"]) >= 60:
            lines.setdefault((r["block_num"], r["par_num"], r["line_num"]), []).append(r["text"].strip())
    return [" ".join(words) for words in lines.values()]


def read(path: str) -> str:
    """The text, one line per line in the image. Raises when it cannot be read; "" means there is none."""
    how = backend()
    if how is None:
        raise RuntimeError("no text reader: on a Mac run `uv sync`, elsewhere install tesseract")
    lines = (_vision if how == "vision" else _tesseract)(_png(path))
    lines = [" ".join(s.split()) for s in lines]
    return "\n".join(s for s in lines if sum(c.isalnum() for c in s) >= 2)[:MAX_CHARS]        # single marks are noise


def works() -> bool:
    """Can the reader read a word we draw ourselves? Asked before a scan: a broken reader would mark every image as having no text."""
    import tempfile

    from PIL import Image, ImageDraw, ImageFont
    im = Image.new("RGB", (640, 200), "white")
    ImageDraw.Draw(im).text((40, 50), "LANTERN", fill="black", font=ImageFont.load_default(90))
    fd, p = tempfile.mkstemp(suffix=".png")
    os.close(fd)
    try:
        im.save(p)
        return "lantern" in read(p).lower()
    except Exception:
        return False
    finally:
        os.unlink(p)


def scan(paths, progress=None, workers: int = 2) -> dict:
    """Read what is new or changed. Two at a time, so the machine stays usable."""
    if not works():
        raise RuntimeError("the text reader does not work here" if backend() else "no text reader: on a Mac run `uv sync`, elsewhere install tesseract")
    return _SIDE.scan([p for p in paths if not private(p)], lambda p: {"text": read(p)}, progress=progress, workers=workers,
                      version=VERSION, checkpoint_every=200, content_addressed=True)


def lookup(path: str) -> str | None:
    """The text, "" if there is none, None if it was not read."""
    return (_SIDE.lookup(path) or {}).get("text")


def find(query: str, limit: int = 60, keep=lambda path: True) -> list[dict]:
    """Images whose text has every word of the query, at the start of a word: [{path, line}], best line first shown.
    Whole-phrase hits come before scattered words."""
    words = re.findall(r"\w+", query.casefold())
    if not words:
        return []
    tests = [re.compile(r"(?<!\w)" + re.escape(w)) if w.isascii() else re.compile(re.escape(w)) for w in words]     # Chinese has no gaps between words
    phrase, hits, seen = " ".join(words), [], set()
    for (path, _, _), e in sorted(_SIDE.entries().items()):
        text = e.get("text")
        if not text or private(path):
            continue
        low = text.casefold()
        if e.get("h") not in seen and all(t.search(low) for t in tests) and keep(path):
            if e.get("h"):
                seen.add(e["h"])            # one card for exact copies
            line = max(text.split("\n"), key=lambda s: sum(bool(t.search(s.casefold())) for t in tests))
            hits.append((phrase not in " ".join(re.findall(r"\w+", low)), path, line))
    return [{"path": p, "line": line} for _, p, line in sorted(hits)[:limit]]
