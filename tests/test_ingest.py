"""New saves by themselves, with their why (CEN-75): the watcher, and the whole way through the HTTP API."""
import base64
import os
import shutil
import threading

import pytest
from PIL import Image

from muser.index import IMAGE_EXTS
from muser.ingest import Ingest, look
from tests.test_feedback import _png, client  # noqa: F401  (fixture)


@pytest.fixture
def box(tmp_path):
    """A watcher over an index that is only a dict; files called bad* cannot be read."""
    drop = tmp_path / "drop"
    drop.mkdir()
    _png(drop / "old.png", 1)
    idx: dict[str, int] = {}

    def add(paths):
        idx.update({p: os.path.getsize(p) for p in paths if "bad" not in p})
    ing = Ingest(IMAGE_EXTS, lambda: dict(idx), add, tmp_path / "home")
    return ing, drop, idx


def test_only_what_is_new_and_settled(box):
    ing, drop, idx = box
    assert ing.health()["state"] == "off" and ing.turn() == 0
    h = ing.watch(str(drop))
    assert h["state"] == "starting" and h["folders"][0]["backlog"] == 1
    new = _png(drop / "new.png", 50)
    assert ing.turn() == 0 and ing.health()["state"] == "behind"     # seen for the first time: may still be written
    _png(drop / "new.png", 60)
    os.utime(new, (1, 1))
    assert ing.turn() == 0                                           # it changed: wait again
    assert ing.turn() == 1 and list(idx) == [new]                    # the old file stays out
    assert ing.turn() == 0 and ing.health()["state"] == "up_to_date"
    # a restart forgets nothing that matters
    again = Ingest(IMAGE_EXTS, ing.indexed, ing.add, ing.file.parent)
    assert again.turn() == 0 and again.turn() == 0 and list(idx) == [new]


def test_what_is_never_taken_in(box):
    ing, drop, idx = box
    ing.watch(str(drop))
    for d in ("proj-securestore", ".stversions"):
        (drop / d).mkdir()
        _png(drop / d / "x.png", 70)
    _png(drop / "a.sync-conflict-20261224.png", 71)
    _png(drop / "bad.png", 72)
    a = _png(drop / "a.png", 73)
    shutil.copy(a, drop / "same.png")
    ing.turn(), ing.turn()
    assert len(idx) == 1
    h = ing.health()
    assert h["failed"] == [str(drop / "bad.png")] and h["copies_skipped"] == 1 and h["state"] == "up_to_date"
    # the kept one goes: its copy takes its place
    kept = next(iter(idx))
    os.remove(kept)
    idx.clear()
    ing.turn()
    assert len(idx) == 1 and kept not in idx
    with pytest.raises(ValueError):
        ing.watch(str(drop / "proj-securestore"))
    assert look(str(drop / "proj-securestore"), IMAGE_EXTS) == {}


def test_why_from_a_text_file_even_if_it_comes_later(box):
    ing, drop, _ = box
    ing.watch(str(drop))
    a = _png(drop / "a.png", 80)
    (drop / "old.txt").write_text("a caption from before")
    (drop / "a.txt").write_text("the low light\n")
    ing.turn(), ing.turn()
    (drop / "a.txt").write_text("the low light, and the stairs")
    ing.turn(), ing.turn()
    (drop / "a.txt").write_text("x" * 5000)
    ing.turn()
    (whys,) = ing.whys.all().values()
    assert [w["text"] for w in whys] == ["the low light", "the low light, and the stairs"]
    assert whys[0]["provenance"] == "conner" and whys[0]["path"] == a


def test_trouble_is_shown_and_tried_again(box, tmp_path):
    ing, drop, idx = box
    ing.watch(str(drop))
    shutil.move(drop, tmp_path / "gone")
    ing.turn()
    h = ing.health()
    assert h["state"] == "error" and h["missing_folders"] == [str(drop)]


@pytest.fixture
def no_extras(monkeypatch):
    """The background extras write to the real ~/.muser: switch them off, and wait for the thread."""
    from muser import aidet, c2pa, color
    monkeypatch.setattr(c2pa, "available", lambda: False)
    monkeypatch.setattr(aidet, "available", lambda: False)
    monkeypatch.setattr(color, "scan", lambda *a, **kw: None)
    yield
    for t in threading.enumerate():
        if t.name == "muser-extras":
            t.join(20)


def test_drop_then_find(client, tmp_path, no_extras):  # noqa: F811
    drop = tmp_path / "drop"
    drop.mkdir()
    assert client.get("/api/ingest").json()["state"] == "off"
    raw = tmp_path / "raw.png"
    Image.new("RGB", (30, 30), (90, 1, 1)).save(raw)
    b64 = base64.b64encode(raw.read_bytes()).decode()
    assert client.post("/api/capture", json={"image_b64": b64}).status_code == 409    # nowhere to put it
    assert client.post("/api/ingest/watch", json={"folder": "/nope"}).status_code == 400
    assert client.post("/api/ingest/watch", json={"folder": str(drop)}).status_code == 200

    # from an agent: found at once, in the folder, with the why
    r = client.post("/api/capture", json={"image_b64": b64, "why": "that red", "actor": "conner"})
    assert r.status_code == 200, r.text
    got = r.json()
    assert os.path.dirname(got["path"]) == str(drop) and got["why"][0]["text"] == "that red"
    again = client.post("/api/capture", json={"image_b64": b64, "why": "that red"}).json()
    assert again["path"] == got["path"] and len(again["why"]) == 1 and len(os.listdir(drop)) == 1
    hit = client.post("/api/ancestors", json={"text": "90"}).json()["results"][0]
    assert hit["image_id"] == got["image_id"] and hit["why"][0]["provenance"] == "conner"

    for body, code in (({}, 400), ({"path": "/nope.png"}, 404), ({"image_b64": "%%"}, 400),
                       ({"path": str(tmp_path / "proj-securestore" / "x.png")}, 400)):
        assert client.post("/api/capture", json=body).status_code == code, body
    assert client.get("/api/status").json()["ingest"]["folders"][0]["folder"] == str(drop)
    assert client.post("/api/ingest/unwatch", json={"folder": str(drop)}).json()["state"] == "off"
