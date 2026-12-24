"""Feedback events and boards (CEN-77): the module, and two sittings through the real HTTP API."""
import os

import numpy as np
import pytest
from PIL import Image

from muser.feedback import Feedback, identify


def _png(path, shade):
    Image.new("RGB", (32, 32), (shade, 40, 90)).save(path)
    return str(path)


@pytest.fixture
def imgs(tmp_path):
    return [_png(tmp_path / f"{i}.png", 10 + 20 * i) for i in range(6)]


def test_last_verdict_wins_and_seen_changes_nothing(tmp_path, imgs):
    fb = Feedback(tmp_path / "home")
    a, b, c = (identify(p) for p in imgs[:3])
    fb.record("proj", "rejected", [a, b])
    fb.record("proj", "seen", [a, c])
    assert set(fb.excluded("proj")) == {a["image_id"], b["image_id"]}
    fb.record("proj", "used", [b])
    assert set(fb.excluded("proj")) == {a["image_id"]}
    assert set(fb.excluded("proj", "seen")) == {x["image_id"] for x in (a, b, c)}
    assert fb.excluded("proj", "none") == {} and fb.excluded("other") == {}


def test_drop_follows_content_not_path(tmp_path, imgs):
    fb = Feedback(tmp_path / "home")
    fb.record("p", "rejected", [identify(imgs[0])])
    moved = str(tmp_path / "moved.png")
    os.rename(imgs[0], moved)
    rows = [{"path": moved}, {"path": imgs[1], "dupes": [imgs[1], moved]}, {"path": imgs[2], "dupes": [imgs[2]]}]
    assert [r["path"] for r in fb.drop(rows, fb.excluded("p"))] == [imgs[2]]


def test_torn_line_is_counted_and_does_not_eat_the_next_event(tmp_path, imgs):
    fb = Feedback(tmp_path / "home")
    fb.record("p", "rejected", [identify(imgs[0])])
    with open(fb.file, "ab") as f:
        f.write(b'{"event_id": "ev_x", "ima')
    fb.record("p", "rejected", [identify(imgs[1])])
    assert len(fb.events("p")) == 2 and fb.unreadable() == 1


def test_bad_input(tmp_path, imgs):
    fb = Feedback(tmp_path / "home")
    a = identify(imgs[0])
    for call in (lambda: fb.record(" ", "seen", [a]), lambda: fb.record("p", "liked", [a]),
                 lambda: fb.excluded("p", "used"), lambda: fb.save_board("p", []),
                 lambda: fb.save_board("p", [a, a])):
        with pytest.raises(ValueError):
            call()
    assert fb.board("../../etc/passwd") is None and fb.board("board_000000000000") is None


# --------------------------------------------------------------------------- #
# Through the service, with a stand-in for the embedding model                #
# --------------------------------------------------------------------------- #
class _Shade:
    """Embeds an image by its red value, and a query by the number it is."""
    name, dim = "shade", 2

    def _v(self, x):
        return [np.cos(x / 200), np.sin(x / 200)]

    def embed_images(self, paths, **_):
        return np.array([self._v(Image.open(p).convert("RGB").getpixel((0, 0))[0]) for p in paths], dtype=np.float32)

    def embed_queries(self, qs, **_):
        return np.array([self._v(float(q)) if q.isdigit() else [1, 0] for q in qs], dtype=np.float32)


@pytest.fixture
def client(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from muser import feedback, index, service

    home = tmp_path / "home"
    real = index.MuserIndex
    idx = real(home / "db")
    monkeypatch.setattr(service, "MuserIndex", lambda *a: idx)
    monkeypatch.setattr(service, "load_model", lambda name: _Shade())
    monkeypatch.setattr(service, "MUSER_HOME", home)
    monkeypatch.setattr(feedback.Feedback.__init__, "__defaults__", (home,))
    c = TestClient(service.create_app())
    c.idx = idx
    return c


def _search(c, k=2, **kw):
    r = c.get("/api/search", params={"q": "10", "k": k, "method": "phash", "dedup": False, **kw})
    assert r.status_code == 200, r.text
    return [x["path"] for x in r.json()["results"]]


def test_two_sittings(client, imgs, tmp_path):
    from muser.registry import DEFAULT_MODEL
    client.idx.add_images(DEFAULT_MODEL, _Shade(), imgs)
    first = _search(client, context="castle")
    assert first == imgs[:2]
    r = client.post("/api/feedback", json={"context": "castle", "kind": "rejected", "paths": [imgs[0]]})
    assert r.json()["recorded"] == 1
    saved = client.post("/api/boards", json={
        "context": "castle", "title": "Gate", "query": "10",
        "images": [{"path": imgs[3], "why": "low light"}, {"path": imgs[1]}]}).json()
    assert saved["model"] == DEFAULT_MODEL and saved["index_version"].endswith("/6")

    # second sitting: a full pack, without the rejected image; other projects are untouched
    assert _search(client, context="castle") == imgs[1:3]
    assert _search(client, context="castle", exclude="seen") == [imgs[2], imgs[4]]   # 0 rejected, 1 and 3 used
    assert _search(client, context="other") == first == _search(client)
    assert client.get("/api/search", params={"q": "10", "context": "castle", "exclude": "x"}).status_code == 400
    r = client.get("/api/search-image", params={"path": imgs[1], "k": 6, "dedup": False, "context": "castle"})
    assert imgs[0] not in [x["path"] for x in r.json()["results"]] and len(r.json()["results"]) == 4
    with open(imgs[1], "rb") as f:
        r = client.post("/api/search-upload", files={"file": f}, data={"k": 2, "context": "castle"})
    assert imgs[0] not in [x["path"] for x in r.json()["results"]] and len(r.json()["results"]) == 2

    # the board reopens as saved, also after a file moved
    moved = str(tmp_path / "elsewhere.png")
    os.rename(imgs[3], moved)
    client.idx.add_images(DEFAULT_MODEL, _Shade(), [moved])
    opened = client.get(f"/api/boards/{saved['board_id']}").json()
    assert opened["board"] == saved and opened["missing"] == []
    assert [(x["path"], x["why"]) for x in opened["results"]] == [(moved, "low light"), (imgs[1], None)]
    os.remove(moved)
    opened = client.get(f"/api/boards/{saved['board_id']}").json()
    assert opened["board"] == saved and opened["missing"] == [saved["image_ids"][0]]
    assert [b["board_id"] for b in client.get("/api/boards", params={"context": "castle"}).json()["boards"]] == [saved["board_id"]]
    assert client.get("/api/boards", params={"context": "other"}).json()["boards"] == []
    kinds = [e["kind"] for e in client.get("/api/feedback", params={"context": "castle"}).json()["events"]]
    assert kinds == ["rejected", "used", "used"]


def test_missing_things_are_errors(client):
    assert client.get("/api/boards/board_nope").status_code == 404
    assert client.post("/api/feedback", json={"context": "p", "kind": "seen", "paths": ["/nope.png"]}).status_code == 404
    assert client.post("/api/boards", json={"context": "p", "images": []}).status_code == 400
