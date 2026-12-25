"""Where a file was downloaded from (CEN-79)."""
import plistlib
import subprocess
import sys

import pytest
from PIL import Image

from muser import records, source as S
from muser.imagerecord import validate


def _says(monkeypatch, *urls, raw=None):
    monkeypatch.setattr(S, "_attribute", lambda path, name=S.ATTR: raw if raw is not None else plistlib.dumps(list(urls), fmt=plistlib.FMT_BINARY))


def test_page_first_then_the_pictures_own_address(monkeypatch):
    _says(monkeypatch, "https://i.pinimg.com/originals/a.jpg", "https://www.pinterest.co.uk/pin/123/")
    assert S.source("x") == {"source_url": "https://www.pinterest.co.uk/pin/123/", "source_image_url": "https://i.pinimg.com/originals/a.jpg", "platform": "pinterest"}
    _says(monkeypatch, "https://pbs.twimg.com/media/a.jpg?format=jpg", "")
    assert S.source("x") == {"source_url": "https://pbs.twimg.com/media/a.jpg?format=jpg", "platform": "x"}
    _says(monkeypatch, "https://notpinterest.example/a.jpg")
    assert S.source("x")["platform"] == "notpinterest.example"


def test_keys_and_logins_are_not_kept():
    assert S.clean("https://me:pw@cdn.example.com:8443/a.png?w=9&X-Amz-Signature=abc&access_token=t&id=7#frag") == "https://cdn.example.com:8443/a.png?w=9&id=7"


def test_only_the_web_counts(monkeypatch):
    for u in ("A Person <a@example.com>", "message:%3Cabc%3E", "file:///Users/me/a.png", "http://localhost:7777/a", "http://muser.local/a", "http://192.168.1.4/a", "http://[bad", ""):
        assert S.clean(u) is None, u
    _says(monkeypatch, "A Person <a@example.com>", "Holiday pictures", "message:%3Cabc%3E")
    assert S.source("x") == {}
    _says(monkeypatch, raw=b"broken")
    assert S.source("x") == {}


def test_a_copy_that_lost_it_keeps_the_record(monkeypatch, tmp_path):
    p = str(tmp_path / "a.png")
    Image.new("RGB", (8, 6), "red").save(p)
    _says(monkeypatch, "https://a.example/a.png", "https://a.example/page")
    (rec,), _ = records.build_records([p], "m", root=tmp_path)
    assert rec["source_url"] == "https://a.example/page" and rec["provenance"]["source_url"] == "harvested" and validate(rec) == []
    _says(monkeypatch, raw=b"")
    (again,), _ = records.build_records([p], "m", previous=[rec], root=tmp_path)
    assert again == rec


@pytest.mark.skipif(sys.platform != "darwin", reason="the attribute is macOS's")
def test_the_real_attribute(tmp_path):
    p = tmp_path / "é.png"
    p.write_bytes(b"x")
    assert S.source(str(p)) == {} == S.source(str(tmp_path / "gone.png"))
    data = plistlib.dumps(["https://a.example/a.png", "https://a.example/page"], fmt=plistlib.FMT_BINARY)
    subprocess.run(["xattr", "-wx", S.ATTR, data.hex(), str(p)], check=True)
    assert S.source(str(p))["source_url"] == "https://a.example/page"


def test_the_id_in_google_drive(monkeypatch, tmp_path):
    p, says = str(tmp_path / "a.png"), {S.DRIVE: b"1AbC_dEfGhIjKlMnOpQrStUv-Wx\0"}
    Image.new("RGB", (8, 6), "red").save(p)
    monkeypatch.setattr(S, "_attribute", lambda path, name=S.ATTR: says.get(name))
    (rec,), _ = records.build_records([p], "m", root=tmp_path)
    assert rec["drive_file_id"] == "1AbC_dEfGhIjKlMnOpQrStUv-Wx" and rec["provenance"]["drive_file_id"] == "harvested" and validate(rec) == []
    for no in (b"local-123456789012345678901234", b"short", b"\xff\xfe", b"", None):
        says[S.DRIVE] = no
        assert S.drive_id(p) is None, no
    (again,), _ = records.build_records([p], "m", previous=[rec], root=tmp_path)
    assert again == rec
