import json

from muser.imagerecord import new_record
from muser.replica import export_replica


def _src(tmp_path):
    a, b = new_record(b"a", why="x", at="t"), new_record(b"b")
    sec = new_record(b"s", path_history=[{"path": "/x/proj-securestore/s.png"}])
    ex = new_record(b"e", excluded=True)
    bad = new_record(b"z"); bad["caption"] = "no provenance"
    p = tmp_path / "in.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in [b, sec, a, ex, bad]) + "\n")
    return p, a, b


def test_filters_sorted_idempotent(tmp_path):
    p, a, b = _src(tmp_path)
    out = tmp_path / "o" / "replica.jsonl"
    s = export_replica(p, out)
    assert (s["exported"], s["excluded"], s["invalid"], s["unchanged"]) == (2, 2, 1, False)
    ids = [json.loads(l)["image_id"] for l in out.read_text().splitlines()]
    assert ids == sorted([a["image_id"], b["image_id"]])
    assert "securestore" not in out.read_text()
    first = out.read_bytes()
    assert export_replica(p, out)["unchanged"] is True and out.read_bytes() == first
    assert len((tmp_path / "o" / "replica.jsonl.runlog").read_text().splitlines()) == 2
