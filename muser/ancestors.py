"""Seed to ancestors (CEN-74): one image, stored image or phrase in, about nine images of one's own out.

Similarity, then only taking things away: no ranking of its own. The order is the search's, and an image is
left out when it is the seed, a copy of one already taken, another version of the same cover, junk, or NSFW.
What was left out is counted, so a short answer explains itself. Pure: the service hands in the search.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable

COUNT = 9
MOST = 60
JUNK_MAX = 70            # 0..100, muser/personal/cleanup.py; from here on an image is a delete candidate
PRIVATE = "proj-securestore"   # never handed to an agent


def private(path: str) -> bool:
    return PRIVATE in path.replace("\\", "/").split("/")


def pick(results: Iterable[dict], k: int, identify: Callable[[str], dict], *, seed_id: str | None = None,
         nsfw: Callable[[str], bool] = lambda p: False, allow_nsfw: bool = False,
         max_junk: int = JUNK_MAX, min_aesthetic: float | None = None) -> tuple[list[dict], Counter]:
    """(taken, reasons left out). An image without a score is kept: unknown is not junk."""
    taken: list[dict] = []
    out: Counter = Counter()
    ids: set[str] = {seed_id} if seed_id else set()
    covers: set[int] = set()
    for r in results:
        if len(taken) == k:
            break
        junk = None if r.get("quality") is None else round(100 * (1 - r["quality"]))
        cover = r.get("album")
        why = None
        if private(r["path"]):
            why = "private"
        elif not allow_nsfw and nsfw(r["path"]):
            why = "nsfw"
        elif junk is not None and junk >= max_junk or r.get("album_removed"):
            why = "junk"
        elif min_aesthetic is not None and r.get("aesthetic_v2") is not None and r["aesthetic_v2"] < min_aesthetic:
            why = "below min_aesthetic"
        elif cover is not None and cover >= 0 and cover in covers:
            why = "copy"
        if why is None:      # reading the file comes last: it is the slow part
            try:
                image_id = identify(r["path"])["image_id"]
            except OSError:
                why = "missing"
            else:
                if image_id == seed_id:
                    why = "seed"
                elif image_id in ids:
                    why = "copy"
        if why:
            out[why] += 1
            continue
        ids.add(image_id)
        if cover is not None and cover >= 0:
            covers.add(cover)
        taken.append({**r, "image_id": image_id, "junk": junk})
    return taken, out


def gather(search: Callable[[int], list[dict]], k: int, identify, **kw) -> tuple[list[dict], Counter]:
    """`pick` from a pool that widens until k are found or the library has no more to give."""
    n, before = k * 3, -1
    while True:
        pool = search(n)
        taken, out = pick(pool, k, identify, **kw)
        # not `len(pool) < n`: the search itself drops dead files and copies, so a short pool can still grow
        if len(taken) == k or len(pool) <= before or n >= 40 * k:
            return taken, out
        n, before = n * 4, len(pool)
