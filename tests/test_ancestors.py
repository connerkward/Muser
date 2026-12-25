"""Seed to ancestors (CEN-74): what is left out, and the whole call through the real HTTP API."""
import base64
import os
import shutil

from PIL import Image

from muser import ancestors
from muser.registry import DEFAULT_MODEL
from tests.test_feedback import _Shade, client, imgs  # noqa: F401  (fixtures)


def _row(p, **kw):
    return {"path": p, "score": 1.0, **kw}


def test_pick_leaves_out_and_counts():
    ids = {"/a": "1", "/a2": "1", "/seed": "s", "/b": "2", "/cover1": "3", "/cover2": "4", "/black": "5", "/x": "6"}

    def identify(p):
        if p == "/gone":
            raise FileNotFoundError(p)
        return {"image_id": ids[p]}
    rows = [_row("/seed"), _row("/a"), _row("/a2"), _row("/gone"), _row("/d/proj-securestore/id.png"),
            _row("/black", quality=0.1), _row("/cover1", album=7), _row("/cover2", album=7), _row("/x"),
            _row("/b", quality=0.9)]
    taken, out = ancestors.pick(rows, 9, identify, seed_id="s", nsfw={"/x"}.__contains__)
    assert [r["path"] for r in taken] == ["/a", "/cover1", "/b"]
    assert [r["junk"] for r in taken] == [None, None, 10]
    assert out == {"seed": 1, "copy": 2, "missing": 1, "private": 1, "junk": 1, "nsfw": 1}


def test_gather_widens_past_the_junk():
    rows = [_row(f"/junk{i}", quality=0.0) for i in range(40)] + [_row(f"/good{i}") for i in range(3)]
    asked = []

    def search(n):
        asked.append(n)
        return rows[:n]
    taken, _ = ancestors.gather(search, 3, lambda p: {"image_id": p})
    assert [r["path"] for r in taken] == ["/good0", "/good1", "/good2"] and asked == [9, 36, 144]
    taken, _ = ancestors.gather(search, 5, lambda p: {"image_id": p})   # fewer than asked for: it still ends
    assert len(taken) == 3


def _ask(c, **kw):
    r = c.post("/api/ancestors", json=kw)
    assert r.status_code == 200, r.text
    return r.json()


def test_all_four_seeds(client, imgs, tmp_path):  # noqa: F811
    assert _ask(client, text="10")["status"] == "not_yet_indexed"
    client.idx.add_images(DEFAULT_MODEL, _Shade(), imgs)
    # the stand-in vectors are so close that the search would call them all copies of each other
    client.idx.search_dedup = lambda model, qv, k, **kw: [
        {"path": p, "name": os.path.basename(p), "score": s, "dupes": [p], "dupe_count": 1}
        for p, s in client.idx.search(model, qv, k=k)]

    a = _ask(client, text="10", k=3)
    assert a["status"] == "ok" and [r["path"] for r in a["results"]] == imgs[:3]
    first = a["results"][0]
    assert client.get(first["thumb_url"]).status_code == client.get(first["original_url"]).status_code == 200
    by_id = _ask(client, image_id=first["image_id"], k=2)
    assert by_id["seed"]["path"] == imgs[0] and [r["path"] for r in by_id["results"]] == imgs[1:3]
    assert by_id["left_out"] == {"seed": 1}
    assert [r["path"] for r in _ask(client, path=imgs[0], k=2)["results"]] == imgs[1:3]
    fresh = tmp_path / "fresh.png"
    Image.new("RGB", (40, 40), (10, 0, 0)).save(fresh)
    b64 = "data:image/png;base64," + base64.b64encode(fresh.read_bytes()).decode()
    a = _ask(client, image_b64=b64)
    assert [r["path"] for r in a["results"]] == imgs and a["seed"]["path"] is None      # all six, no more exist

    # a board's note comes back with the image; a rejected one stays away in its project only
    client.post("/api/boards", json={"context": "castle", "actor": "conner", "images": [{"path": imgs[1], "why": "low light"}]})
    client.post("/api/feedback", json={"context": "castle", "kind": "rejected", "paths": [imgs[0]]})
    a = _ask(client, text="10", k=2, context="castle")
    assert [r["path"] for r in a["results"]] == imgs[1:3]
    assert [(w["text"], w["provenance"]) for w in a["results"][0]["why"]] == [("low light", "conner")]
    assert _ask(client, text="10", k=1)["results"][0]["path"] == imgs[0]

    copy = str(tmp_path / "copy.png")
    shutil.copy(imgs[0], copy)
    client.idx.add_images(DEFAULT_MODEL, _Shade(), [copy])
    a = _ask(client, text="10", k=6)
    assert len({r["image_id"] for r in a["results"]}) == 6 and a["left_out"] == {"copy": 1}


def test_bad_seeds(client, imgs):  # noqa: F811
    client.idx.add_images(DEFAULT_MODEL, _Shade(), imgs)
    for body, code in (({}, 400), ({"text": "10", "path": imgs[0]}, 400), ({"text": "10", "k": 0}, 400),
                       ({"image_id": "img_nope"}, 404), ({"path": "/nope.png"}, 404), ({"image_b64": "%%"}, 400),
                       ({"image_b64": base64.b64encode(b"not an image").decode()}, 400)):
        r = client.post("/api/ancestors", json=body)
        assert r.status_code == code, (body, r.text)


def test_an_id_the_records_know_is_found_without_reading_the_library(client, imgs):  # noqa: F811
    from muser import feedback, service
    from muser.records import write_records
    client.idx.add_images(DEFAULT_MODEL, _Shade(), imgs)
    write_records(imgs, DEFAULT_MODEL, service.MUSER_HOME / "records.jsonl", root=service.MUSER_HOME)
    last = feedback.identify(client.idx.paths(DEFAULT_MODEL)[-1])
    feedback._hashed.cache_clear()
    r = client.get("/api/record", params={"image_id": last["image_id"]})
    assert r.status_code == 200 and r.json()["image_id"] == last["image_id"]
    assert feedback._hashed.cache_info().misses == 1
