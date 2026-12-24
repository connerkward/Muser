"""Follow an index run from outside. `POST /api/index` answers at once and the service works on; the CLI and the MCP server wait here."""
from __future__ import annotations

import time
from collections.abc import Callable

EVERY = 1.0     # seconds between looks; the service shows the result for four before it clears it


def follow(status: Callable[[], dict], folder: str, on_progress: Callable[[int, int], None] | None = None,
           at_most: float | None = None) -> dict | None:
    """The finished task (`added`, `updated`, `removed`, `total`), or None: still running after `at_most` seconds, or it ended and
    its result was cleared before we looked. Raises RuntimeError when indexing failed. `status` returns `/api/status`."""
    end = None if at_most is None else time.monotonic() + at_most
    while True:
        task = status().get("task") or {}
        if task.get("folder") != folder or not str(task.get("kind")).startswith("indexing"):
            return None
        if task["kind"] == "indexing_done":
            return task
        if task["kind"] == "indexing_error":
            raise RuntimeError(task.get("error") or "indexing failed")
        if on_progress:
            on_progress(task.get("done", 0), task.get("total", 0))
        if end is not None and time.monotonic() >= end:
            return None
        time.sleep(EVERY)
