"""The hosted copy end to end (CEN-76): this side's sync against the real Worker code on stand-ins for D1 and Vectorize."""
import base64
import hashlib
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest
from PIL import Image

from muser import hosted as H
from muser.feedback import Feedback, identify
from muser.imagerecord import new_record

NODE = shutil.which("node")
_v = re.match(r"v(\d+)\.(\d+)", subprocess.run([NODE, "--version"], capture_output=True, text=True).stdout) if NODE else None
needs_node = pytest.mark.skipif(not _v or tuple(map(int, _v.groups())) < (22, 13), reason="needs Node 22.13 or later (node:sqlite)")
HOSTED = Path(__file__).parents[1] / "hosted"


@pytest.fixture
def worker():
    started = []

    def start():
        tokens = json.dumps({n: {"sha256": hashlib.sha256(t.encode()).hexdigest(), "role": n} for n, t in (("push", "p"), ("read", "r"))})
        p = subprocess.Popen([NODE, "test/serve.js"], cwd=HOSTED, env={**os.environ, "TOKENS": tokens}, stdout=subprocess.PIPE, text=True)
        started.append(p)
        url = f"http://127.0.0.1:{int(p.stdout.readline())}"
        return H.Hosted(url, "p", tries=1), H.Hosted(url, "r", tries=1)
    yield start
    for p in started:
        p.kill()
        p.wait()


@pytest.fixture
def library(tmp_path):
    """12 pictures in a row by likeness, their records and vectors as export-replica writes them."""
    recs, vecs = [], []
    folder = tmp_path / "secret-parent" / "ideas"
    folder.mkdir(parents=True)
    for n in range(12):
        f = folder / f"{n}.png"
        Image.new("RGB", (640, 400), (20 * n, 60, 90)).save(f)
        r = new_record(f.read_bytes(), why="the roof line" if n == 3 else None, at="2026-12-01T00:00:00Z",
                       path_history=[{"path": str(f), "seen_at": f"2026-12-{n + 1:02d}T00:00:00Z"}], embedding_model="m", provenance={"embedding_model": "derived"})
        recs.append(r)
        vecs.append({"image_id": r["image_id"], "model": "m", "vector": [1.0, n / 10, 0.5]})
    return tmp_path, recs, vecs


def _write(tmp, recs, vecs):
    (tmp / "x.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    (tmp / "v.jsonl").write_text("".join(json.dumps(v) + "\n" for v in vecs))
    return tmp / "x.jsonl", tmp / "v.jsonl"


@needs_node
def test_mac_off_seed_to_ancestors(worker, library):
    tmp, recs, vecs = library
    push, read = worker()
    home, ids = tmp / "home", [r["image_id"] for r in recs]
    recs[4] = {**recs[4], "source_url": "https://pinterest.com/pin/1/", "platform": "pinterest"}
    recs[11] = {**recs[11], "path_history": [{"path": "/x/proj-securestore/a.png", "seen_at": "2026-12-30T00:00:00Z"}]}
    Feedback(home).record("tea", "rejected", [identify(recs[1]["path_history"][0]["path"])])
    s = H.sync(push, *_write(tmp, recs, vecs), root=home)
    assert (s["images"], s["new"], s["without_thumbnail"]) == (11, 11, 0)

    # everything below is answered by the hosted copy alone
    a = read.call("POST", "/api/ancestors", {"image_id": ids[0], "context": "tea"})
    assert a["status"] == "ok" and [r["image_id"] for r in a["results"]] == ids[2:11] and a["left_out"] == {"seed": 1, "context": 1}
    assert "secret-parent" not in json.dumps(a) and a["results"][1]["card"]["why"] == "the roof line" and a["results"][0]["folder"] == "ideas"
    assert [r["card"]["source"] for r in a["results"][1:3]] == [None, {"source_url": "https://pinterest.com/pin/1/", "platform": "pinterest"}]
    assert all(r["thumb_url"] for r in a["results"]) and ids[11] not in json.dumps(read.call("GET", "/api/status")) + json.dumps(a)
    read.call("POST", "/api/feedback", {"context": "tea", "kind": "rejected", "image_ids": [ids[2]]})
    board = read.call("POST", "/api/boards", {"context": "tea", "images": [{"image_id": ids[4], "why": "calm"}]})

    # the next sync brings the feedback home once, and sends only what changed
    recs[5] = {**recs[5], "why": [{"text": "sails", "at": "2026-12-02T00:00:00Z", "provenance": "conner"}]}
    del recs[6], vecs[6]
    s = H.sync(push, *_write(tmp, recs, vecs), root=home)
    assert (s["new"], s["changed"], s["deleted"], s["feedback_fetched"]) == (0, 1, 1, 3)
    fb = Feedback(home)
    assert set(fb.excluded("tea")) == {ids[1], ids[2]} and fb.board(board["board_id"])["why_notes"] == {ids[4]: "calm"}
    s = H.sync(push, *_write(tmp, recs, vecs), root=home)
    assert (s["new"], s["changed"], s["deleted"], s["feedback_fetched"]) == (0, 0, 0, 0) and len(fb.events()) == 3

    # thrown away and filled again: the same answers, the board and the verdicts are still there
    push2, read2 = worker()
    assert H.sync(push2, *_write(tmp, recs, vecs), root=home)["feedback_fetched"] == 0
    q = {"image_id": ids[0], "context": "tea"}
    strip = lambda r: [{k: v for k, v in x.items() if k != "thumb_url"} for x in r["results"]]
    assert strip(read2.call("POST", "/api/ancestors", q)) == strip(read.call("POST", "/api/ancestors", q))
    assert read2.call("GET", f"/api/boards/{board['board_id']}")["image_ids"] == [ids[4]]
    # its own list starts at 1 again; the place is kept per copy, not per address, or this would be passed over
    read2.call("POST", "/api/feedback", {"context": "sea", "kind": "used", "image_ids": [ids[7]]})
    assert H.sync(push2, *_write(tmp, recs, vecs), root=home)["feedback_fetched"] == 1
    assert len(H._places(home)) == 2 and "127.0.0.1" not in json.dumps(H._places(home))


@needs_node
def test_a_phrase_asked_with_the_mac_off_is_searched_by_meaning_after_the_next_sync(worker, library):
    tmp, recs, vecs = library
    push, read = worker()
    ids, files, calls = [r["image_id"] for r in recs], _write(tmp, recs, vecs), []

    def embed(model, phrases):
        calls.append((model, phrases))
        return [[1.0, 1.1, 0.5]] * len(phrases)                  # points at the last picture

    ask = lambda text: read.call("POST", "/api/ancestors", {"text": text, "k": 3})
    assert H.sync(push, *files, root=tmp / "home", embed=embed)["phrases"] == 0 and calls == []   # nothing waits: no model is loaded
    first = ask(" Calm Roof ")
    assert first["status"] == "degraded_text" and [r["image_id"] for r in first["results"]] == [ids[3]]   # by the word "roof" in a note
    assert ask("zeppelin")["status"] == "empty" and read.call("GET", "/api/status")["phrases_waiting"] == 2
    assert H.sync(push, *files, root=tmp / "home")["phrases"] == 0                                        # a sync without a model leaves them waiting

    assert H.sync(push, *files, root=tmp / "home", embed=embed)["phrases"] == 2
    assert calls == [("m", ["calm roof", "zeppelin"])]
    again = ask("calm roof")
    assert again["status"] == "ok" and "message" not in again and [r["image_id"] for r in again["results"]] == ids[:-4:-1]
    assert again["results"][0]["score"] == pytest.approx(1.0) and ask("Zeppelin")["status"] == "ok"
    assert ask("quiet roof")["status"] == "degraded_text"         # a different phrase is still only words
    with pytest.raises(H.HostedError, match="409"):
        push.call("POST", "/push/phrases", {"model": "other", "phrases": []})
    with pytest.raises(H.HostedError, match="403"):
        read.call("GET", "/push/phrases")


@needs_node
def test_a_half_export_does_not_empty_the_copy(worker, library, monkeypatch):
    tmp, recs, vecs = library
    push, read = worker()
    more = [new_record(bytes([n]), embedding_model="m", provenance={"embedding_model": "derived"}) for n in range(30)]
    all_recs, all_vecs = recs + more, vecs + [{"image_id": r["image_id"], "model": "m", "vector": [0.0, 1.0, n / 9]} for n, r in enumerate(more)]
    s = H.sync(push, *_write(tmp, all_recs, all_vecs), root=tmp / "home")
    assert s["without_thumbnail"] == 30
    with pytest.raises(H.HostedError, match="allow-shrink"):
        H.sync(push, *_write(tmp, recs, vecs), root=tmp / "home")
    assert read.call("GET", "/api/status")["images"] == 42
    H.sync(push, *_write(tmp, recs, vecs), root=tmp / "home", allow_shrink=True)
    assert read.call("GET", "/api/status")["images"] == 12


def test_choose_keeps_what_was_spoken_of_then_the_newest(library):
    _, recs, _ = library
    assert [recs.index(r) for r in H.choose(recs, 3)] == [3, 11, 10]


def test_no_token_over_plain_http():
    with pytest.raises(H.HostedError, match="https"):
        H.Hosted("http://muser.example", "p")


def test_row_has_no_path_and_its_digest_follows_the_content(library):
    _, recs, _ = library
    a = H.row(recs[3])
    assert "secret-parent" not in json.dumps(a) and a["folder"] == "ideas" and a["day"] == "2026-12-04"
    assert H.row({**recs[3], "caption": "a roof"})["digest"] != a["digest"] == H.row(json.loads(json.dumps(recs[3])))["digest"]


class _Index:
    """The three things publish asks of the index, over a folder: a picture's vector follows from its red."""
    def __init__(self, folder):
        self.folder = folder

    def paths(self, model):
        return sorted(map(str, self.folder.iterdir()))

    def vectors_for(self, model, paths):
        return {p: [1.0, Image.open(p).convert("RGB").getpixel((0, 0))[0] / 200, 0.5] for p in paths}

    def version(self, model):
        return 7


@needs_node
def test_publish_takes_in_what_was_given_there_and_sends_the_rest(worker, tmp_path, monkeypatch):
    from muser.ingest import Whys
    monkeypatch.setattr("muser.ingest._now", lambda: "2099-01-01T00:00:00Z")      # a why keeps the time it was given, not that of the sync
    push, read = worker()
    home, drop = tmp_path / "home", tmp_path / "drop"
    drop.mkdir()
    for n in range(4):
        Image.new("RGB", (64, 40), (20 * n, 60, 90)).save(drop / f"{n}.png")
    ids, idx = [identify(p)["image_id"] for p in _Index(drop).paths("m")], _Index(drop)
    s = H.publish(push, idx, "m", root=home)
    assert (s["images"], s["new"], s["captures"], s["captures_left"]) == (4, 4, 0, 0)

    new = tmp_path / "new.jpg"
    Image.new("RGB", (64, 40), (90, 60, 90)).save(new)
    b64 = lambda data: base64.b64encode(data).decode()
    given = read.call("POST", "/api/capture", {"image_b64": b64(new.read_bytes()), "why": "that red", "why_by": "conner"})
    read.call("POST", "/api/capture", {"image_b64": b64(b"\xff\xd8\xff broken")})
    read.call("POST", "/api/capture", {"image_id": ids[1], "why": "calm"})
    at = push.call("GET", "/push/captures")["captures"][0]["at"]

    # nowhere to save it: it stays there, and that is said
    s = H.publish(push, idx, "m", root=home)
    assert (s["captures"], s["captures_left"]) == (0, 3) and len(list(drop.iterdir())) == 4 and Whys(home).all() == {}
    (home / "watch.json").write_text(json.dumps({"folders": {str(drop): {"since": "", "backlog": []}}}))
    s = H.publish(push, idx, "m", root=home)
    assert (s["captures"], s["captures_left"], len(s["captures_broken"]), s["new"], s["changed"]) == (3, 0, 1, 1, 1)
    whys = Whys(home).all()
    assert [(w["text"], w["provenance"], w["at"]) for w in whys[given["image_id"]]] == [("that red", "conner", at)]
    assert [w["text"] for w in whys[ids[1]]] == ["calm"]
    (saved,) = [p for p in drop.iterdir() if p.suffix == ".jpg"]
    assert saved.read_bytes() == new.read_bytes()

    a = read.call("POST", "/api/ancestors", {"image_id": given["image_id"], "k": 9})           # the new image is a seed now
    assert a["status"] == "ok" and {r["image_id"] for r in a["results"]} == set(ids)
    assert [[w["text"] for w in r["why"]] for r in a["results"] if r["image_id"] == ids[1]] == [["calm"]]     # once, not twice
    s = H.publish(push, idx, "m", root=home)
    assert (s["new"], s["changed"], s["deleted"], s["captures"]) == (0, 0, 0, 0)


@needs_node
def test_a_run_that_stops_halfway_loses_and_doubles_nothing(worker, library, monkeypatch):
    from muser.ingest import Whys
    tmp, recs, vecs = library
    push, read = worker()
    home, drop = tmp / "home", tmp / "drop"
    drop.mkdir()
    H.sync(push, *_write(tmp, recs, vecs), root=home)
    (home / "watch.json").write_text(json.dumps({"folders": {str(drop): {"since": "", "backlog": []}}}))
    f = tmp / "n.png"
    Image.new("RGB", (9, 9), "red").save(f)
    read.call("POST", "/api/capture", {"image_b64": base64.b64encode(f.read_bytes()).decode(), "why": "one"})
    call = push.call

    def cut(method, path, *a, **kw):
        if path == "/push/took":
            raise H.HostedError("the line went dead")
        return call(method, path, *a, **kw)
    monkeypatch.setattr(push, "call", cut)
    with pytest.raises(H.HostedError):
        H.take_captures(push, home)
    monkeypatch.setattr(push, "call", call)
    assert H.take_captures(push, home) == {"captures": 1, "captures_left": 0, "captures_broken": []}
    assert len(list(drop.iterdir())) == 1 and sum(map(len, Whys(home).all().values())) == 1
