from muser.imagerecord import append_why, exportable, image_id, new_record, validate

D = b"hello-image"


def test_id_stable_and_content_derived():
    assert image_id(D) == image_id(D) and image_id(D).startswith("img_") and image_id(D) != image_id(b"x")


def test_new_record_valid():
    r = new_record(D, why="love the grain", at="2026-12-14")
    assert validate(r) == []
    assert r["why"][0]["provenance"] == "conner"


def test_perception_needs_derived():
    r = new_record(D)
    r["caption"] = "a dog"
    assert any("derived" in x for x in validate(r))
    r["provenance"] = {"caption": "derived"}
    assert validate(r) == []


def test_bad_id_and_provenance():
    r = new_record(D, why="x", at="t")
    r["image_id"] = "img_bad"
    r["why"][0]["provenance"] = "me"
    assert len(validate(r)) == 2


def test_why_append_only():
    r = new_record(D, why="first", at="t1")
    append_why(r, "later", "t2", "agent")
    assert [w["text"] for w in r["why"]] == ["first", "later"] and validate(r) == []


def test_securestore_not_exportable():
    r = new_record(D, path_history=[{"path": "x/proj-securestore/a.png", "seen_at": "t"}])
    assert not exportable(r) and exportable(new_record(D))
