"""What an image's card and record say (CEN-79)."""
import json
import os
import plistlib

from PIL import Image

from muser import card
from muser.feedback import Feedback, identify
from muser.imagerecord import validate
from muser.ingest import Whys
from muser.records import build_records
from tests.test_feedback import _Shade, _png, client, imgs  # noqa: F401  (fixtures)

R = {"path": "/x/ideas-stairs/a.png", "image_id": "img_a", "score": 0.93, "folder": "/x/ideas-stairs", "file_date": "2026-03-02"}


def _card(**kw):
    return card.card(R, **{"whys": [], "boards": [], "use": None, "day": {}, **kw})


def test_his_words_come_first_and_a_guess_is_called_one():
    agent = {"text": "good contrast", "at": "2026-01-01T00:00:00Z", "provenance": "agent", "board_id": None}
    his = {"text": "the low light on the stairs", "at": "2026-02-01T00:00:00Z", "provenance": "conner", "board_id": None}
    c = _card(whys=[agent, his], seed_text="Stairs and light")
    assert (c["why"], c["why_by"], c["inferred"]) == (his["text"], "conner", None)
    assert c["explain"]["why_match"] == ["light", "stairs"] and '"stairs"' in c["now"]
    c = _card()
    assert c["why"] is None and c["inferred"].startswith("inference:") and "ideas-stairs" in c["inferred"]


def test_strongest_tie_and_when_last_shown():
    use = {"last_surfaced": "2026-05-01T10:00:00Z", "used_in": ["castle"]}
    board = {"title": "Gate", "context_id": "castle", "created_at": "2026-04-01T00:00:00Z"}
    assert _card(boards=[board], use=use, cluster="stairs")["tie"] == 'on the board "Gate" (2026-04-01)'
    assert _card(use=use, cluster="stairs")["tie"] == "used in castle"
    c = _card(cluster="stairs", seed_cluster="stairs")
    assert c["tie"] == "in the group stairs" and c["explain"]["same_cluster"] and "not shown before" in c["now"]
    assert "last shown 2026-05-01" in _card(use=use)["now"] and _card()["tie"] is None


def test_record_carries_whys_boards_use_and_camera_date(tmp_path):
    a = str(tmp_path / "a.jpg")
    ex = Image.Exif()
    ex.get_ifd(0x8769)[0x9003] = "2019:07:04 18:30:00"
    Image.new("RGB", (8, 6), "red").save(a, exif=ex)
    me, fb = identify(a), Feedback(tmp_path)
    Whys(tmp_path).add(me, "that red")
    b = fb.save_board("castle", [{**me, "why": "for the gate"}])
    fb.record("castle", "used", [me])
    fb.record("barn", "rejected", [me])
    (rec,), _ = build_records([a], "m", root=tmp_path)
    assert validate(rec) == [] and rec["captured_at"] == "2019-07-04T18:30:00"
    assert [(w["text"], w["provenance"]) for w in rec["why"]] == [("that red", "conner"), ("for the gate", "agent")]
    assert rec["board_ids"] == [b["board_id"]]
    assert (rec["use"]["used_in"], rec["use"]["rejected_in"]) == (["castle"], ["barn"])
    (again,), _ = build_records([a], "m", previous=[rec], root=tmp_path)
    assert json.dumps(again, sort_keys=True) == json.dumps(rec, sort_keys=True)      # nothing said twice


def test_the_image_page(client, imgs, monkeypatch):  # noqa: F811
    from muser.index import uid_for
    from muser.registry import DEFAULT_MODEL
    client.idx.add_images(DEFAULT_MODEL, _Shade(), imgs)
    page = lambda: client.get("/api/image-detail", params={"uid": uid_for(imgs[0])}).json()  # noqa: E731
    assert (page()["why"], page()["boards"], page()["use"], page()["source"]) == ([], [], None, None)
    client.post("/api/capture", json={"path": imgs[0], "why": "that red", "actor": "conner"})
    client.post("/api/boards", json={"context": "castle", "title": "Gate", "images": [{"path": imgs[0], "why": "for the gate"}]})
    d = page()
    assert [(w["text"], w["provenance"]) for w in d["why"]] == [("that red", "conner"), ("for the gate", "agent")]
    (b,) = client.get("/api/boards").json()["boards"]
    (r,) = client.get(f"/api/boards/{b['board_id']}").json()["results"]
    assert b["cover"] == imgs[0] and (r["uid"], r["hidden"]) == (uid_for(imgs[0]), False)
    os.rename(imgs[0], imgs[0] + ".away.png")
    assert client.get("/api/boards").json()["boards"][0]["cover"] is None
    assert d["boards"][0]["title"] == "Gate" and d["use"]["used_in"] == ["castle"]


def test_through_the_api(client, imgs, tmp_path, monkeypatch):  # noqa: F811
    from muser.registry import DEFAULT_MODEL
    monkeypatch.setattr("muser.source._attribute", lambda path: plistlib.dumps(["https://i.pinimg.com/a.jpg", "https://pinterest.com/pin/1/"]))
    client.idx.add_images(DEFAULT_MODEL, _Shade(), imgs)
    client.post("/api/capture", json={"path": imgs[0], "why": "that red", "actor": "conner"})
    c = client.post("/api/ancestors", json={"text": "10", "k": 1}).json()["results"][0]["card"]
    assert c["why"] == "that red" and "not shown before" in c["now"]
    assert c["source"] == {"source_url": "https://pinterest.com/pin/1/", "source_image_url": "https://i.pinimg.com/a.jpg", "platform": "pinterest"}
    client.post("/api/feedback", json={"context": "x", "kind": "seen", "paths": [imgs[0]]})
    a = client.post("/api/ancestors", json={"text": "10", "k": 1}).json()["results"][0]
    assert "last shown" in a["card"]["now"]
    rec = client.get("/api/record", params={"image_id": a["image_id"]}).json()
    assert rec["why"][0]["text"] == "that red" and rec["use"]["seen"] == 1 and validate(rec) == []
    assert client.get("/api/record", params={"path": "/etc/passwd"}).status_code == 404
    assert client.get("/api/record").status_code == 400
    os.mkdir(tmp_path / "proj-securestore")
    p = _png(tmp_path / "proj-securestore" / "s.png", 200)
    client.idx.add_images(DEFAULT_MODEL, _Shade(), [p])
    assert client.get("/api/record", params={"path": p}).status_code == 403
