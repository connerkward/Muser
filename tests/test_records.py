import json

from PIL import Image

from muser import records
from muser.imagerecord import append_why, content_hash, file_image_id, validate
from muser.records import build_records, replica_vectors, write_records
from muser.replica import build_replica, load_records


def _img(path, color):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 6), color).save(path)
    return str(path)


def test_records_valid_deduped_and_derived(tmp_path):
    a = _img(tmp_path / "ideas" / "a.png", "red")
    b = _img(tmp_path / "ideas" / "copy.png", "red")
    (tmp_path / "captions.jsonl").write_text(json.dumps({"path": b, "caption": "a red square"}) + "\n")
    (tmp_path / "scores.json").write_text(json.dumps({"scores": {a: {"aesthetic_v2": 0.7, "nsfw": 0.1}}}))
    recs, stats = build_records([a, b], "m", root=tmp_path)
    assert stats["records"] == 1 and validate(recs[0]) == []
    r = recs[0]
    assert (r["caption"], r["aesthetic"], r["width"], r["height"]) == ("a red square", 0.7, 8, 6)
    assert [h["path"] for h in r["path_history"]] == [a, b] and r["capture_folder"] == "ideas"
    assert r["why"] == [] and r["provenance"]["caption"] == "derived"


def test_rebuild_keeps_why_and_moved_paths(tmp_path):
    a = _img(tmp_path / "a.png", "blue")
    out = tmp_path / "records.jsonl"
    write_records([a], "m", out, root=tmp_path)
    recs = load_records(out)
    append_why(recs[0], "the grain", "2026-12-23")
    out.write_text(json.dumps(recs[0]) + "\n")
    moved = str(tmp_path / "moved.png")
    (tmp_path / "a.png").rename(moved)
    write_records([moved], "m", out, root=tmp_path)
    r = load_records(out)[0]
    assert r["why"][0]["text"] == "the grain"
    assert [h["path"] for h in r["path_history"]] == [a, moved]
    first = out.read_text()
    write_records([moved], "m", out, root=tmp_path)
    assert out.read_text() == first  # idempotent


def test_securestore_copy_excludes_content_and_vector(tmp_path):
    open_copy = _img(tmp_path / "ideas" / "s.png", "green")
    secret = _img(tmp_path / "proj-securestore" / "s.png", "green")
    ok = _img(tmp_path / "ideas" / "ok.png", "white")
    recs, _ = build_records([open_copy, secret, ok], "m", root=tmp_path)
    text, stats = build_replica(recs)
    assert stats == {"exported": 1, "excluded": 1, "invalid": 0}
    vec, missing = replica_vectors(text, {open_copy: [1, 0], secret: [1, 0], ok: [0, 1]})
    assert missing == 0 and [json.loads(l)["vector"] for l in vec.splitlines()] == [[0.0, 1.0]]
    # still excluded after the secure copy is gone
    again, _ = build_records([open_copy], "m", previous=recs, root=tmp_path)
    assert build_replica(again)[1]["excluded"] == 1


def test_vector_skipped_when_path_now_holds_other_bytes(tmp_path):
    a = _img(tmp_path / "a.png", "black")
    recs, _ = build_records([a], "m", root=tmp_path)
    _img(tmp_path / "a.png", "yellow")
    assert replica_vectors(build_replica(recs)[0], {a: [1.0]}) == ("", 1)


def test_unchanged_files_are_not_read_again(tmp_path, monkeypatch):
    a, b = _img(tmp_path / "a.png", "red"), _img(tmp_path / "b.png", "blue")
    out = tmp_path / "records.jsonl"
    write_records([a, b], "m", out, root=tmp_path)
    first, read = out.read_text(), []
    monkeypatch.setattr(records, "content_hash", lambda data: read.append(1) or content_hash(data))
    write_records([a, b], "m", out, root=tmp_path)
    assert read == [] and out.read_text() == first
    _img(tmp_path / "b.png", "green")
    write_records([a, b], "m", out, root=tmp_path)
    known = records.Known(tmp_path)
    assert len(read) == 1 and known.paths_of(file_image_id(b)) == [b]
    known.file.write_text("{torn")                       # only a cache: it is made again
    assert records.Known(tmp_path).entries == {}
