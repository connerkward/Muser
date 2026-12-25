"""A picture is found by the words of its why or board note (CEN-75)."""
import os

import pytest

from muser.card import find_whys
from muser.registry import DEFAULT_MODEL
from tests.test_feedback import _png, _Shade, client, imgs  # noqa: F401  (fixtures)


def _w(text, by="agent", at="2026-01-01"):
    return {"text": text, "at": at, "provenance": by, "board_id": None}


def test_which_notes_count():
    whys = {"a": [_w("Timber meeting room, low ceiling")], "b": [_w("a timber boat"), _w("the room", at="2026-02-01")],
            "c": [_w("meeting rooms in timber", "conner")], "d": [_w("雨の茶館")], "e": [_w("mushrooms, timbered meetings")]}

    def ids(q, **kw):
        return [i for i, _ in find_whys(q, whys, **kw)]
    assert ids("a meeting room with the timber") == ["c", "a"]      # every word in one note; Conner's own first; "mushrooms" is no room
    assert ids("Rooms") == ["c", "b", "a"] and ids("茶館") == ["d"]
    assert ids("the") == ids("") == ids("of a") == ids("room (") [3:] == []
    assert ids("timber", without=["boats"]) == ["c", "e", "a"] and "b" in ids("timber")


@pytest.fixture
def lib(client, imgs):  # noqa: F811
    client.idx.add_images(DEFAULT_MODEL, _Shade(), imgs)
    client.idx.search_dedup = lambda model, qv, k, **kw: [
        {"path": p, "name": os.path.basename(p), "score": s, "dupes": [p], "dupe_count": 1}
        for p, s in client.idx.search(model, qv, k=k, folder=kw.get("folder"), meta=kw.get("meta"))]
    return client


def _get(c, q, **kw):
    r = c.get("/api/search", params={"q": q, "k": 4, **kw})
    assert r.status_code == 200, r.text
    return r.json()["results"]


def test_search_and_ancestors(lib, imgs, tmp_path):  # noqa: F811
    say = "drop test, timber meeting room ceiling"
    assert _get(lib, "timber ceiling")[0]["path"] == imgs[0]             # by likeness alone the last one is last
    lib.post("/api/capture", json={"path": imgs[5], "why": say, "actor": "conner"})
    lib.post("/api/boards", json={"context": "hall", "images": [{"path": imgs[4], "why": "the ceiling in timber"}]})
    rs = _get(lib, "timber ceiling")
    assert [r["path"] for r in rs] == [imgs[5], imgs[4], imgs[0], imgs[1]]
    assert rs[0]["found_by"] == "why" and rs[0]["found_why"]["text"] == say and rs[1]["found_why"]["board_id"]
    assert "found_by" not in rs[2] and rs[0]["score"] < rs[2]["score"]    # its own likeness, not a made-up one
    assert [r["path"] for r in _get(lib, "drop, test", match="all")][0] == imgs[5]
    assert "found_by" not in _get(lib, "timber, -ceiling")[0]
    assert all("found_by" not in r for r in _get(lib, "timber ceiling", folder=str(tmp_path / "other")))
    assert [r.get("found_by") for r in _get(lib, "timber ceiling", min_width=33)] == []
    # the next page only adds
    assert [r["path"] for r in _get(lib, "timber ceiling", k=6)][:4] == [r["path"] for r in rs]

    a = lib.post("/api/ancestors", json={"text": "timber ceiling", "k": 3}).json()["results"]
    assert [r["path"] for r in a] == [imgs[5], imgs[4], imgs[0]]
    assert a[0]["found_by"] == "why" and a[0]["card"]["now"].startswith("found by the words of its note")
    lib.post("/api/feedback", json={"context": "hall", "kind": "rejected", "paths": [imgs[5]]})
    assert [r["path"] for r in _get(lib, "timber ceiling", context="hall")][:2] == [imgs[4], imgs[0]]


def test_the_note_follows_the_picture_and_never_crowds_out_the_search(lib, imgs, tmp_path):  # noqa: F811
    lib.post("/api/capture", json={"path": imgs[5], "why": "a red gate", "actor": "conner"})
    moved = str(tmp_path / "it's elsewhere.png")
    os.rename(imgs[5], moved)
    lib.idx.add_images(DEFAULT_MODEL, _Shade(), [moved])
    assert _get(lib, "gate")[0]["path"] == moved
    os.mkdir(tmp_path / "proj-securestore")
    p = _png(tmp_path / "proj-securestore" / "s.png", 200)
    lib.idx.add_images(DEFAULT_MODEL, _Shade(), [p])
    lib.post("/api/boards", json={"context": "x", "images": [{"path": p, "why": "secret gate"}]})
    assert all(r.get("found_by") is None for r in _get(lib, "secret gate"))
    for i in range(1, 5):
        lib.post("/api/capture", json={"path": imgs[i], "why": f"gate {i}"})
    rs = _get(lib, "gate")
    assert [r.get("found_by") for r in rs] == ["why", "why", None, None] and rs[2]["path"] == imgs[0]
