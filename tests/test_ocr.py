"""Text inside images (CEN-79)."""
import sys

import pytest
from PIL import Image, ImageDraw, ImageFont

from muser import facets, ocr, records
from muser.imagerecord import validate
from tests.test_feedback import _Shade, client, imgs  # noqa: F401  (fixtures)


@pytest.fixture
def side(tmp_path, monkeypatch):
    monkeypatch.setattr(facets, "MUSER_HOME", tmp_path / "home")
    monkeypatch.setattr(ocr, "_SIDE", facets.Sidecar("ocr"))
    return ocr._SIDE


def _poster(path, text, **save):
    im = Image.new("RGB", (900, 400), "white")
    ImageDraw.Draw(im).multiline_text((40, 60), text, fill="black", font=ImageFont.load_default(80))
    if save.get("exif"):
        im = im.rotate(90, expand=True)         # stored lying down, with a note that says so
    im.save(path, **save)
    return str(path)


def test_there_is_a_reader_on_a_mac():
    assert sys.platform != "darwin" or ocr.backend() == "vision"


@pytest.mark.skipif(ocr.backend() is None, reason="no text reader here")
def test_reads_a_poster(tmp_path, side):
    a = _poster(tmp_path / "a.png", "OPENING NIGHT\nHarbour Hall")
    turned = Image.Exif()
    turned[0x0112] = 6
    b = _poster(tmp_path / "b.jpg", "Winter Market", exif=turned)
    c = str(tmp_path / "c.png")
    Image.new("RGB", (300, 300), "teal").save(c)
    (tmp_path / "proj-securestore").mkdir()
    secret = _poster(tmp_path / "proj-securestore" / "s.png", "PASSWORD")
    cache = ocr.scan([a, b, c, secret])
    assert "opening night" in cache[a]["text"].lower() and "harbour hall" in cache[a]["text"].lower()
    assert "winter market" in cache[b]["text"].lower() and cache[c]["text"] == "" and secret not in cache
    assert [h["path"] for h in ocr.find("night opening")] == [a] and ocr.find("password") == []


def test_find_and_record(tmp_path, side, monkeypatch):
    ps = [str(tmp_path / f"{i}.png") for i in range(3)]
    for i, p in enumerate(ps):
        Image.new("RGB", (8, 6 + i), "red").save(p)
    said = dict(zip(ps, ["the night before\nopening", "Opening Night\nat the hall", "下雨天的茶館"]))
    monkeypatch.setattr(ocr, "works", lambda: True)
    monkeypatch.setattr(ocr, "read", said.__getitem__)
    ocr.scan(ps)
    assert [h["path"] for h in ocr.find("opening night")] == [ps[1], ps[0]]     # the phrase first
    assert ocr.find("opening night")[0]["line"] == "Opening Night"
    assert ocr.find("pening") == [] and len(ocr.find("open")) == 2 and [h["path"] for h in ocr.find("茶館")] == [ps[2]]
    recs, _ = records.build_records(ps, "m", root=tmp_path / "home")
    assert sorted(r["ocr"] for r in recs) == sorted(said.values()) and all(validate(r) == [] for r in recs)


def test_a_broken_reader_marks_nothing(tmp_path, side, monkeypatch):
    monkeypatch.setattr(ocr, "read", lambda p: "")
    with pytest.raises(RuntimeError):
        ocr.scan([_poster(tmp_path / "a.png", "X")])
    assert not side.exists()


def test_through_the_api(client, imgs, side, monkeypatch):  # noqa: F811
    from muser.registry import DEFAULT_MODEL
    client.idx.add_images(DEFAULT_MODEL, _Shade(), imgs)
    monkeypatch.setattr(ocr, "works", lambda: True)
    monkeypatch.setattr(ocr, "read", lambda p: "Opening Night" if p == imgs[0] else "")
    ocr.scan(imgs)
    r = client.get("/api/ocr", params={"q": "night"}).json()
    assert [x["path"] for x in r["results"]] == [imgs[0]] and r["read"] == r["indexed"] == len(imgs)
    folder = str(__import__("pathlib").Path(imgs[0]).parent)
    assert len(client.get("/api/ocr", params={"q": "night", "folder": folder}).json()["results"]) == 1
    assert client.get("/api/ocr", params={"q": "night", "folder": folder + "x"}).json()["results"] == []
    assert client.get("/api/image-detail", params={"uid": r["results"][0]["uid"]}).json()["ocr"] == "Opening Night"
